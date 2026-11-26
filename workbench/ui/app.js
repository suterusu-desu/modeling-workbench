"use strict";
const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const media = (path) =>
  "/media/" + path.split("/").map(encodeURIComponent).join("/");
let state,
  gate,
  chosen,
  angle = 0,
  partFilter = "body";
async function request(path, body) {
  const response = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const value = await response.json();
  if (!response.ok) throw Error(value.error || "Request failed");
  return value;
}
function panel(path, label) {
  return (
    '<figure class="panel"><figcaption class="panel-title">' +
    esc(label) +
    '</figcaption><a target="_blank" rel="noopener" href="' +
    media(path) +
    '"><img src="' +
    media(path) +
    '" alt="' +
    esc(label) +
    '"></a></figure>'
  );
}
const previewId = new URLSearchParams(location.search).get("candidate");
function draw() {
  const entries = Object.values(state.candidates);
  const multipart = entries.some(c => ["body","head","garment"].includes(c.slot));
  const row = state.candidates[previewId] || state.candidates[state.selected] || state.candidates[state.assembly?.rig_candidate];
  if (!state.candidates[chosen]) chosen = state.selected || entries[0]?.id;
  const candidates = multipart ? entries.filter(c => c.slot === partFilter) : entries;
  if (gate === "2" && multipart && !candidates.some(c=>c.id===chosen)) chosen = candidates[0]?.id;
  const part = state.candidates[chosen]?.slot;
  const decision = state.decisions[gate === "2" && ["body","head","garment"].includes(part) ? "2-" + part : gate];
  const selected = gate === "2" && decision?.target !== chosen ? null : decision;
  const work = $("work");
  $("name").textContent = state.name;
  document
    .querySelectorAll("[data-gate]")
    .forEach((b) =>
      b.setAttribute("aria-current", String(b.dataset.gate === gate)),
    );
  $("message").textContent = selected
    ? (selected.action === "approve" ? "Approved" : "Changes requested") +
      (selected.note ? " · " + selected.note : "")
    : "";
  $("note").value = selected?.note || "";
  $("decision").hidden = true;
  $("approve").disabled = false;
  if (gate === "1") {
    if (!state.turnaround) {
      work.innerHTML =
        "<p>Prepare a concept and register its eight views to review the turnaround.</p>";
      if (state.concept) work.innerHTML += panel(state.concept, "Concept");
      return;
    }
    work.innerHTML =
      '<div class="panels">' +
      panel(state.concept, "Original concept") +
      Object.entries(state.turnaround.views).map(([name,path]) => panel(path,name)).join("") +
      panel(state.turnaround.sheet, state.turnaround.views["head-front"] ? "Body and head · four cardinal views each" : "Eight generated views") +
      (state.turnaround.garment_sheet ? panel(state.turnaround.garment_sheet,"Outer garment guides") : "") +
      "</div>";
    $("approve").textContent = "Approve turnaround";
  } else if (gate === "assembly") {
    const a=state.assembly;
    if (!a) {work.textContent="Select the body, head and outerwear at Gate 2, then run workbench assemble to preview the collar fit.";return;}
    work.innerHTML='<div class="panels">'+panel(a.seam,"Collar seam")+panel(a.silhouette,"Front silhouette")+panel(a.back,"Back silhouette")+'</div>';
    const form=document.createElement("form");
    const fields=[["Head scale",a.fit.head_scale ?? 1],...["X","Y","Z"].map((axis,i)=>["Neck "+axis+" (m)",a.fit.neck_offset?.[i] ?? 0])];
    const inputs=fields.map(([name,value])=>{
      const label=document.createElement("label"), input=document.createElement("input");
      input.type="number";input.step="any";input.required=true;input.value=value;
      label.append(name+" ",input);form.append(label);return input;
    });
    const rebuild=document.createElement("button");
    rebuild.textContent="Render adjusted fit";form.append(rebuild);work.append(form);
    form.onsubmit=async event=>{
      event.preventDefault();rebuild.disabled=true;
      try {state=await request("/api/assembly",{revision:state.revision,head_scale:inputs[0].valueAsNumber,neck_offset:inputs.slice(1).map(i=>i.valueAsNumber)});draw();}
      catch(error){$("message").textContent=error.message;rebuild.disabled=false;}
    };
    return;
  } else if (gate === "2") {
    if (!entries.length) {
      work.textContent =
        "Import a Studio GLB or FBX to compare its geometry from eight angles.";
      return;
    }
    work.innerHTML =
      '<div class="controls"><label>Orbit <input id="orbit" type="range" min="0" max="7" value="' +
      angle +
      '"></label><output>' +
      angle * 45 +
      '°</output></div><div class="panels" id="orbits"></div><p><label>Review candidate <select id="choice"></select></label></p>';
    if (multipart) {
      const label=document.createElement("label"), filter=document.createElement("select");
      for (const s of ["body","head","garment"]) if(entries.some(c=>c.slot===s)) filter.add(new Option(s,s));
      if(!candidates.length){partFilter=filter.value;draw();return;}
      filter.value=partFilter;filter.onchange=()=>{partFilter=filter.value;draw();};
      label.append("Compare ",filter);work.prepend(label);
    }
    const update = () => {
      $("orbits").innerHTML = candidates
        .map((c) => panel(c.frames[angle], c.label + " · " + c.id.slice(0, 8)))
        .join("");
      work.querySelector("output").textContent = angle * 45 + "°";
    };
    update();
    $("orbit").oninput = (e) => {
      angle = Number(e.target.value);
      update();
    };
    candidates.forEach((c) =>
      $("choice").add(new Option((c.slot ? c.slot + " · " : "") + c.label + " · " + c.id.slice(0, 8), c.id)),
    );
    $("choice").value = chosen;
    $("choice").onchange = (e) => {
      chosen = e.target.value;
      draw();
    };
    const slot = state.candidates[chosen]?.slot;
    if (entries.some(c=>c.slot)) {
      const summary=document.createElement("p");
      summary.textContent=["body","head","garment"].map(s=>s+" · "+(state.candidates[state.selected_parts?.[s]]?.label || "Awaiting selection")).join(" / ");
      work.append(summary);
    }
    $("approve").textContent = slot ? "Select "+slot : "Select candidate";
  } else {
    if (!row) {
      work.textContent =
        "Select a candidate at Gate 2 to review its rig, pose and materials.";
      return;
    }
    work.innerHTML =
      "<h2>" +
      esc(row.label) +
      '</h2><div class="panels">' +
      (row.layers ? panel(row.layers.bare_turntable, "Poncho off · eight views") +
        panel(row.layers.dressed_turntable, "Poncho on · eight views") +
        panel(row.layers.bare_expressions, "Poncho off · expressions") +
        panel(row.layers.dressed_expressions, "Poncho on · expressions") : "") +
      panel(row.frames[0], "Imported pose") +
      panel(row.upper, "Upper-region detail") +
      (row.face_test ? panel(row.face_test.sheet, "Facial expressions") : "") +
      Object.entries(row.face_test?.views || {}).map(([name,path]) => panel(path,name)).join("") +
      (row.pose
        ? panel(row.pose.image, "Pose · " + row.pose.parameters.bone)
        : "") +
      '</div><p><a href="' +
      media(row.report) +
      '" target="_blank" rel="noopener">Full Blender inspection</a></p><div id="facts"></div>';
    if (row.face_test) {
      const summary = document.createElement("p");
      const link = document.createElement("a");
      link.href = media(row.face_test.report);
      link.textContent = row.face_test.geometry_pass ? "Face geometry check passed" : "Face geometry needs revision";
      summary.append(link);
      work.append(summary);
    }
    if(row.layers?.deformation){const clip=document.createElement("video");clip.controls=true;clip.src=media(row.layers.deformation);clip.setAttribute("aria-label","Walk and arms-up deformation");work.append(clip);}
    if (row.motion) {
      const clip = document.createElement("video");
      clip.controls = true;
      clip.src = media(row.motion.video);
      clip.setAttribute("aria-label", "Facial performance");
      const players = document.createElement("div");
      players.className = "panels";
      if (row.motion.reference) {
        const reference = document.createElement("video");
        reference.src = media(row.motion.reference);
        reference.preload = "metadata";
        reference.setAttribute("aria-label", "Source performance");
        clip.addEventListener("play", () => {
          reference.currentTime = clip.currentTime;
          reference.play().catch(() => clip.pause());
        });
        clip.addEventListener("pause", () => reference.pause());
        clip.addEventListener("seeked", () => {reference.currentTime = clip.currentTime;});
        players.append(reference);
      }
      players.append(clip);
      work.append(players);
    }
    const runFace = document.createElement("button");
    runFace.type = "button";
    runFace.textContent = "Run CPU face test";
    runFace.onclick = async () => {
      runFace.disabled = true;
      $("message").textContent = "Fitting the face and rendering expressions…";
      try {
        state = await request("/api/face-test", {candidate: row.id, revision: state.revision});
        draw();
      } catch (error) {
        $("message").textContent = error.message;
        runFace.disabled = false;
      }
    };
    if (row.id === state.selected) work.append(runFace);
    if (row.layers) {
      const link = document.createElement("a");
      link.href = media(row.layers.blend);
      link.textContent = "Download layered Blender scene";
      link.download = "layered.blend";
      work.append(link);
    }
    if (row.face_test) {
      for (const [key, title] of [["bone_blink", "Bone-driven blink"], ["glb", "Facial GLB"], ["binding", "Blink binding"], ["license", "Template license"]]) {
        const link = document.createElement("a");
        if (!row.face_test[key]) continue;
        link.href = media(row.face_test[key]);
        link.textContent = title;
        work.append(" · ", link);
      }
      if (!row.face_test.geometry_pass) $("approve").disabled = true;
    }
    const facts = $("facts");
    request(media(row.report))
      .then((report) => {
        const verts = report.meshes.reduce((n, m) => n + m.vertices, 0);
        const bones = report.armatures.reduce((n, r) => n + r.bones.length, 0);
        const summary = document.createElement("p");
        summary.textContent =
          verts.toLocaleString() +
          " vertices · " +
          bones +
          " bones · floor at " +
          report.floor_z.toFixed(3) +
          " m";
        facts.append(summary);
        const table = document.createElement("table");
        const header = table.createTHead().insertRow();
        for (const title of [
          "Mesh",
          "Faces",
          "UV maps",
          "Material slots",
          "Open edges",
          "Unweighted vertices",
        ]) {
          const th = document.createElement("th");
          th.textContent = title;
          header.append(th);
        }
        const body = table.createTBody();
        for (const mesh of report.meshes) {
          const tr = body.insertRow();
          for (const value of [
            mesh.name,
            mesh.faces.toLocaleString(),
            mesh.uv_layers.join(", ") || "None",
            mesh.slots.map((s) => s || "Empty").join(", ") || "None",
            mesh.boundary_edges,
            mesh.deform_weights?.unweighted ?? "No bound rig",
          ]) {
            tr.insertCell().textContent = value;
          }
        }
        facts.append(table);
      })
      .catch((e) => {
        facts.textContent = e.message;
      });
    if (!row.pose && !(row.assembled_parts && row.face_test?.geometry_pass && row.layers?.deformation)) {
      work.insertAdjacentHTML(
        "beforeend",
        "<p>Capture a named bone with <code>workbench pose</code> before sign-off, or record the missing rig as a requested change.</p>",
      );
      $("approve").disabled = true;
    }
    $("approve").textContent = "Sign off rig, pose & material";
  }
  const subject = gate === "1" ? state.turnaround : gate === "2" ? state.candidates[chosen] : row;
  if (subject?.art_hold) {
    $("message").textContent = "Art review hold · " + subject.art_hold;
    $("approve").disabled = true;
  }
  $("decision").hidden = gate === "3" && row?.id !== state.selected;
}
async function reload() {
  state = await request("/api/project");
  if (!gate) {
    gate = Object.keys(state.candidates).length ? "2" : "1";
    if (state.concept && state.decisions["1"]?.action !== "approve") gate = "1";
    if (state.selected || (location.hash === "#gate3" && (state.candidates[previewId] || state.assembly?.rig_candidate))) gate = "3";
    if (location.hash === "#assembly" && state.assembly) gate = "assembly";
    if (location.hash === "#gate2") gate = "2";
  }
  draw();
}
document.querySelectorAll("[data-gate]").forEach(
  (b) =>
    (b.onclick = () => {
      gate = b.dataset.gate;
      draw();
    }),
);
$("reload").onclick = () =>
  reload().catch((e) => ($("message").textContent = e.message));
$("decision").onsubmit = async (e) => {
  e.preventDefault();
  const action = e.submitter.value;
  const main = document.querySelector("main");
  if (main.inert) return;
  main.inert = true;
  $("reload").disabled = true;
  try {
    state = await request("/api/decision", {
      gate,
      action,
      candidate: gate === "3" ? state.selected : chosen || null,
      note: $("note").value,
      revision: state.revision,
    });
    if (action === "approve" && gate !== "3" && !(gate === "2" && state.candidates[chosen]?.slot && !state.selected)) gate = String(Number(gate) + 1);
    draw();
  } catch (err) {
    $("message").textContent = err.message;
  } finally {
    main.inert = false;
    $("reload").disabled = false;
  }
};
reload().catch((e) => ($("message").textContent = e.message));
