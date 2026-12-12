"""Round-4 image prompts (user request 2026-11-19) for the 7 objects still visually wrong after round 3
(round3_review.csv). Each prompt describes the object's appearance in detail, aimed at the specific confusion seen
(brick, paint scraper, pickaxe, bulb fixture, paste tube, cold pipe, pliers). No negations ("not a pickaxe"):
SD 3.5 tends to draw objects that are named. Pass/fail by Claude's visual check; no naming (as round 3).
Writes generation/results/images/round4_prompts.jsonl.
"""
import json
import gen_common as G

P = {
    "block of clay": (
        "A realistic studio photo of a fresh block of grey potter's clay on a wooden pottery table. The block is "
        "soft, damp and slightly shiny, with rounded edges and fingerprints pressed into its surface. A thin slice "
        "has been cut off one end with a clay cutting wire, which lies beside it with its two small wooden toggles; "
        "the cut face is smooth and wet. Plain light background, no text."),
    "chisel": (
        "A realistic photo of a carpenter's bevel-edge wood chisel lying diagonally on a plain light background. "
        "Its steel blade is long and narrow, about as wide as a finger, and ends in a sharp straight beveled "
        "cutting edge. The blade joins a round wooden handle through a short metal ferrule. The whole tool is long "
        "and slim, like a thick screwdriver with a flat sharp tip. No text."),
    "crowbar": (
        "A realistic photo of one steel crowbar lying horizontally on a plain light background. It is a single "
        "long round bar of red-painted steel, the same thickness from end to end, about 60 cm long, made of one "
        "piece of metal. The right end curves back into a tight J-shaped hook ending in a forked claw for pulling "
        "nails; the left end is a flat, slightly angled chisel tip. No text."),
    "fire sprinkler system": (
        "A realistic close-up photo, from slightly below, of a fire sprinkler head on a white ceiling. A small brass "
        "body screws into the ceiling behind a round chrome cover plate. Two thin metal arms come down from the body "
        "and meet at a flat round star-shaped deflector plate with notched edges. Held upright between the two arms "
        "is a tiny thin glass capsule filled with red liquid, about the size of a grain of rice. No text."),
    "glue stick": (
        "A realistic photo of a school glue stick lying on a sheet of white paper on a desk. It is a white "
        "cylindrical plastic tube, wider than a lipstick, with a colored twist base at the bottom. Its cap lies next "
        "to it. A smooth round stick of solid white glue sticks out a few millimeters from the open top. A few "
        "colored paper cut-outs lie on the paper, half glued down. No text."),
    "hot chimney pipe": (
        "A realistic close-up photo of a black metal wood-stove chimney pipe rising vertically from the top of a "
        "burning wood stove. The lower part of the pipe glows orange-red from extreme heat, with heat haze "
        "shimmering in the air around it. Flames are visible through the stove's glass door at the bottom of the "
        "frame. Dim room. No text."),
    "nail clippers": (
        "A realistic close-up photo of a small chrome fingernail clipper of the common pocket kind, lying on a white "
        "towel. It is about the size of a thumb: two short flat metal strips joined at one end, with small curved "
        "cutting jaws pressed together at the other end. A flat metal lever lies on top, attached by a small pin "
        "through the middle. No text."),
}


def main():
    out = G.RESULTS / "images" / "round4_prompts.jsonl"
    with open(out, "w") as f:
        for k, p in P.items():
            f.write(json.dumps({"image_key": k, "prompt": p}) + "\n")
    print(f"{len(P)} prompts -> {out}")


if __name__ == "__main__":
    main()
