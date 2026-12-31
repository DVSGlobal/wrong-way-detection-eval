"""Reads the pictures from a video file."""

import av

FPS = 5


def decode(video):
    with av.open(video) as file:
        stream = file.streams.video[0]
        stream.thread_type = "AUTO"
        yield from (frame for frame in file.decode(stream) if frame.time is not None)


def pictures(video, fps=FPS):
    """(time in seconds, picture) for each frame we look at."""
    last = -1
    for frame in decode(video):
        turn = int(frame.time * fps + 0.01)
        if turn > last:
            last = turn
            yield frame.time, frame.to_ndarray(format="rgb24")


def pictures_at(video, times):
    """The picture at each of these times."""
    left, found, picture = sorted(set(times)), {}, None
    for frame in decode(video):
        if not left:
            break
        if frame.time < left[0] - 0.001:
            continue
        picture = frame.to_ndarray(format="rgb24")
        while left and frame.time >= left[0] - 0.001:
            found[left.pop(0)] = picture
    return found | {t: picture for t in left}  # past the end of the video: the last one
