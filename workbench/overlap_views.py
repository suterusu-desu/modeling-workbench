"""Pose overlap views on CPU in the registered world frame."""
from pathlib import Path
import numpy as np
from .cage_review import wire_pixels
from .skin_transfer import EmbreeScene, TriangleMesh

def render(actor, faces, cage, cage_faces, center, width, output, *, size=1024, views=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source,receiver=EmbreeScene(),EmbreeScene()
    keep=(TriangleMesh(source,np.asarray(cage,"f"),cage_faces),TriangleMesh(receiver,np.asarray(actor,"f"),faces))
    paths={}
    for label,angle in (views or {"front":0,"three-quarter":45,"profile":90}).items():
        path=output/(label+".png")
        wire_pixels(cage,cage_faces,source,actor,faces,receiver,center,width,angle,size).save(path)
        paths[label]=str(path)
    return paths
