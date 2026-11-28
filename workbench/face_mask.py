"""Connected components of native mesh faces."""

def components(faces):
    pending = set(faces)
    while pending:
        group = set()
        todo = [pending.pop()]
        while todo:
            f = todo.pop()
            group.add(f)
            for e in f.edges:
                for near in e.link_faces:
                    if near in pending:
                        pending.remove(near)
                        todo.append(near)
        yield group
