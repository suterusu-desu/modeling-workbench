"""Review synchronised pose columns at real time and slow playback."""
from pathlib import Path
import tempfile
import os

from PIL import Image, ImageDraw


def schedule(phases, fps=30, *, close=.24, hold=.12, reopen=.24, rest=.25, speed=1.):
    """Map legacy smoothstep action timing to actual measured samples."""
    import numpy as np
    p = np.asarray(phases, dtype=float)
    if (p.ndim != 1 or len(p)<2 or p[0]!=0 or p[-1]!=1 or not (np.diff(p)>0).all()
            or not all(np.isfinite([close, hold, reopen, rest, speed])) or min(close,reopen,speed)<=0
            or min(hold,rest)<0 or not isinstance(fps,int) or not 1<=fps<=240):
        raise ValueError('Provide increasing phases from zero to one and finite positive playback timing')
    result=[]
    for frame in range(max(1,round((close+hold+reopen+rest)*fps/speed))):
        t=frame/fps*speed
        u=t/close if t<close else 1 if t<close+hold else max(0.,1-(t-close-hold)/reopen)
        result.append(int(np.argmin(abs(p-u*u*(3-2*u)))))
    return result


def encode(columns, phases, output, *, fps=30, speed=1., labels=True, reopening=None, **timing):
    """Encode actual captured panels and verify every frame can be decoded."""
    import av
    if not columns or any(len(seq)!=len(phases) for seq in columns.values()):
        raise ValueError('Every column needs one frame per pose')
    if reopening is not None and (list(reopening)!=list(columns) or any(len(seq)!=len(phases) for seq in reopening.values())):
        raise ValueError('Reopening columns must match the closing views and phase count')
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    indices=schedule(phases,fps,speed=speed,**timing)
    with Image.open(next(iter(columns.values()))[0]) as first:
        w,h=first.size
    header = 32 if labels else 0
    size=((w*len(columns)+1)//2*2,(h+header+1)//2*2)
    fd,name=tempfile.mkstemp(dir=target.parent,suffix='.mp4');os.close(fd)
    try:
        with av.open(name,'w') as video:
            stream=video.add_stream('libx264',rate=fps)
            stream.width,stream.height=size;stream.pix_fmt='yuv420p'
            stream.thread_count=2
            for frame,i in enumerate(indices):
                panel=Image.new('RGB',size,(28,30,32));draw=ImageDraw.Draw(panel)
                after_contact = frame*speed/fps>=timing.get('close',.24)+timing.get('hold',.12)
                current=reopening if reopening is not None and after_contact else columns
                for col,(label,seq) in enumerate(current.items()):
                    with Image.open(seq[i]) as im:
                        if im.size!=(w,h):raise ValueError('Review cameras must use the same output size')
                        panel.paste(im.convert('RGB'),(col*w,header))
                    if labels:draw.text((col*w+7,8),label,fill='white')
                for packet in stream.encode(av.VideoFrame.from_image(panel)):video.mux(packet)
            for packet in stream.encode():video.mux(packet)
        with av.open(name) as video:
            if sum(1 for _ in video.decode(video=0))!=len(indices):raise ValueError('Incomplete review video')
        os.replace(name,target)
    finally:
        Path(name).unlink(missing_ok=True)
    return {'path':str(target),'fps':fps,'speed':speed,'source_indices':indices,'phases':list(phases)}
