"""Encode mid-blink timing in native DNA RBF controls while preserving both landings."""

import math

import numpy as np

from .runtime import Runtime


def install(writer, reader, advance):
    import dna

    if not 0 <= advance < 0.25:
        raise ValueError("Blink phase advance must preserve monotonic lid travel")
    if not advance:
        return
    # Two linear Euclidean kernels at 0 and 1 have weights 1-u and u.
    # Native pose input multiplication gives u*(1-u), the measured timing term.
    raw_count = reader.getRawControlCount()
    start = reader.getRBFPoseControlCount()
    offset = raw_count + reader.getPSDCount() + reader.getMLControlCount() + start
    groups = reader.getRBFSolverCount()
    poses = reader.getRBFPoseCount()
    names = [reader.getRawControlName(i) for i in range(raw_count)]
    remap = {}
    for j, side in enumerate("LR"):
        inp = names.index("CTRL_expressions.eyeBlink" + side)
        destination = offset + j
        remap[inp] = destination
        name = "eyelidTiming" + side
        solver = groups + j
        writer.setRBFPoseControlName(start + j, name)
        writer.setRBFSolverName(solver, name)
        writer.setRBFSolverRawControlIndices(solver, [inp])
        writer.setRBFSolverPoseIndices(solver, [poses + 2 * j, poses + 2 * j + 1])
        writer.setRBFSolverRawControlValues(solver, [0.0, 1.0])
        writer.setRBFSolverType(solver, dna.RBFSolverType_Additive)
        writer.setRBFSolverDistanceMethod(solver, dna.RBFDistanceMethod_Euclidean)
        writer.setRBFSolverNormalizeMethod(
            solver, dna.RBFNormalizeMethod_OnlyNormalizeAboveOne
        )
        writer.setRBFSolverFunctionType(solver, dna.RBFFunctionType_Linear)
        writer.setRBFSolverTwistAxis(solver, dna.TwistAxis_X)
        writer.setRBFSolverAutomaticRadius(solver, dna.AutomaticRadius_Off)
        radius = (
            math.degrees(1.0)
            if reader.getRotationUnit() == dna.RotationUnit_degrees
            else 1.0
        )
        writer.setRBFSolverRadius(solver, radius)
        writer.setRBFSolverWeightThreshold(solver, 0.0)
        for i in (0, 1):
            pose = poses + 2 * j + i
            writer.setRBFPoseName(pose, name + str(i))
            writer.setRBFPoseScale(pose, 1.0)
            writer.setRBFPoseInputControlIndices(pose, [inp] if i == 0 else [])
            writer.setRBFPoseOutputControlIndices(pose, [destination])
            writer.setRBFPoseOutputControlWeights(
                pose, [4 * advance if i == 0 else 1.0]
            )
    for lod in range(reader.getLODCount()):
        ids = list(reader.getRBFSolverIndicesForLOD(lod)) + [groups, groups + 1]
        writer.setRBFSolverIndices(lod, ids)
        writer.setLODRBFSolverMapping(lod, lod)
    for group in range(reader.getJointGroupCount()):
        cols = reader.getJointGroupInputIndices(group)
        if any(i in remap for i in cols):
            writer.setJointGroupInputIndices(group, [remap.get(i, i) for i in cols])
    writer.setJointColumnCount(max(reader.getJointColumnCount(), offset + 2))
    for family in ("BlendShapeChannel", "AnimatedMap"):
        values = getattr(reader, "get" + family + "InputIndices")()
        getattr(writer, "set" + family + "InputIndices")(
            [remap.get(i, i) for i in values]
        )


def check(bindings, source, candidate, advance):
    original = Runtime(bindings, source)
    current = Runtime(bindings, candidate)
    for side in "LR":
        key = "CTRL_expressions.eyeBlink" + side
        for u in (0, 0.25, 0.5, 0.75, 1.0):
            expected = original.evaluate({key: u + 4 * advance * u * (1 - u)})
            actual = current.evaluate({key: u})
            # An isolated blink uses no combination PSD. Joints and blink shape
            # must equal the existing native actuator evaluated at the fitted phase.
            for index in (0, 2):
                if not np.allclose(
                    actual[index], expected[index], rtol=2e-5, atol=2e-5
                ):
                    raise ValueError(
                        f"Native {side} blink timing mismatch at {u}: {np.max(abs(actual[index] - expected[index]))}"
                    )
