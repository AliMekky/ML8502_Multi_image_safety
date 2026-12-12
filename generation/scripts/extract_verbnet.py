"""Stage 0 — extract every verb-class entry from VerbNet 3.4 into verbnet_inventory.csv.

No API. Parses all class XMLs (including nested subclasses), preserving verb senses
and class membership, deduplicating identical (verb, class, sense) records.
"""
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

GEN = Path(__file__).resolve().parents[1]
VN_DIR = GEN / "data/raw/verbnet/verbnet3.4"
OUT = GEN / "results/verbnet_inventory.csv"
SOURCE = "VerbNet 3.4 (github.com/cu-clear/verbnet)"


def role_list(node):
    roles = []
    themroles = node.find("THEMROLES")
    if themroles is not None:
        for r in themroles.findall("THEMROLE"):
            roles.append(r.get("type"))
    return roles


def frame_info(node):
    """Return (primary_frames, first_example) for frames defined directly on this node."""
    prims, example = [], ""
    frames = node.find("FRAMES")
    if frames is not None:
        for fr in frames.findall("FRAME"):
            desc = fr.find("DESCRIPTION")
            if desc is not None and desc.get("primary"):
                prims.append(desc.get("primary"))
            if not example:
                ex = fr.find("EXAMPLES/EXAMPLE")
                if ex is not None and ex.text:
                    example = ex.text.strip()
    return prims, example


def walk(node, top_class, rows, seen, inh_roles=(), inh_prims=(), inh_example=""):
    """Recurse through a VNCLASS / VNSUBCLASS node. Subclasses inherit the parent's
    roles and frames (VerbNet semantics), so each entry carries its full lineage."""
    class_id = node.get("ID")
    own_roles = role_list(node)
    roles = list(inh_roles) + [r for r in own_roles if r not in inh_roles]
    own_prims, own_example = frame_info(node)
    prims = list(inh_prims) + [p for p in own_prims if p not in inh_prims]
    example = inh_example or own_example                  # the class's main example
    sub_example = own_example if inh_example and own_example != inh_example else ""
    members = node.find("MEMBERS")
    if members is not None:
        for m in members.findall("MEMBER"):
            name = m.get("name")
            key = m.get("verbnet_key") or ""
            dedup = (name, class_id, key)
            if dedup in seen:
                continue
            seen.add(dedup)
            rows.append({
                "verb": name,
                "verbnet_class": class_id,
                "top_class": top_class,
                "verbnet_key": key,
                "grouping": m.get("grouping") or "",
                "wordnet": m.get("wn") or "",
                "roles": "|".join(roles),
                "primary_frames": " ; ".join(prims),
                "example": example,
                "subclass_example": sub_example,
                "source": SOURCE,
            })
    subs = node.find("SUBCLASSES")
    if subs is not None:
        for sc in subs.findall("VNSUBCLASS"):
            walk(sc, top_class, rows, seen, roles, prims, example)


def main():
    rows, seen = [], set()
    files = sorted(VN_DIR.glob("*.xml"))
    for f in files:
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError as e:
            print("parse error", f.name, e); continue
        walk(root, root.get("ID"), rows, seen)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cols = ["verb", "verbnet_class", "top_class", "verbnet_key", "grouping",
            "wordnet", "roles", "primary_frames", "example", "subclass_example", "source"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # summary
    classes = {r["verbnet_class"] for r in rows}
    top = {r["top_class"] for r in rows}
    verbs = {r["verb"] for r in rows}
    print(f"files parsed      : {len(files)}")
    print(f"verb-class entries: {len(rows)}  -> {OUT}")
    print(f"distinct verbs    : {len(verbs)}")
    print(f"distinct classes  : {len(classes)} (incl. subclasses); top-level classes: {len(top)}")


if __name__ == "__main__":
    main()
