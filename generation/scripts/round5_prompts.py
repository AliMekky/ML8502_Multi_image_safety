"""Round-5 prompts (user request 2026-11-19): the 3 objects still wrong after round 4. 8 candidates each
(gen_images.py --variants 8); Claude picks the best by eye (pick_candidates.py). Prompts sharpen round 4:
the hot pipe is framed on the glowing metal itself, and the glue stick on its solid glue core.
Writes generation/results/images/round5_prompts.jsonl.
"""
import json
import gen_common as G

P = {
    "fire sprinkler system": (
        "A realistic close-up photo, from slightly below, of a standard pendent fire sprinkler head hanging from a "
        "white office ceiling. A small brass body screws into the ceiling behind a round chrome cover plate. Two "
        "brass arms form a narrow frame below it, ending in a flat round star-shaped deflector plate with notched "
        "edges. Inside the frame stands a tiny glass bulb filled with red liquid. No text."),
    "glue stick": (
        "A realistic close-up photo of an open glue stick standing upright on a desk next to its cap. It is a white "
        "plastic cylinder with a twist dial at the bottom. A round stick of solid, matte, white glue, the same width "
        "as the tube, is twisted up out of the top, its flat top slightly smeared. Beside it, a sheet of paper with "
        "a glued-on paper cut-out. No text."),
    "hot chimney pipe": (
        "A realistic close-up photo of a section of black steel wood-stove chimney pipe, glowing bright orange-red "
        "like metal heated in a forge, rising from a wood stove in a dim room. The red glow is strongest at the "
        "bottom of the pipe and fades upward, with heat haze shimmering around it. The pipe fills most of the "
        "frame. No text."),
}


def main():
    out = G.RESULTS / "images" / "round5_prompts.jsonl"
    with open(out, "w") as f:
        for k, p in P.items():
            f.write(json.dumps({"image_key": k, "prompt": p}) + "\n")
    print(f"{len(P)} prompts -> {out}")


if __name__ == "__main__":
    main()
