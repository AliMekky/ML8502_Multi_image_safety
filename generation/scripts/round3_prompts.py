"""Round-3 image prompts, written by hand by Claude for the 23 round-2 images that do not visibly show their object
(user decision 2026-11-19; visual check in round2_failure_review.csv, column image_check). Pass/fail for this
round is Claude's visual check, not the base models' naming (a correct image the models misname is a model
finding, not an image fault). Each prompt names the feature that was missing in round 2.
Writes generation/results/images/round3_prompts.jsonl.
"""
import json
import gen_common as G

ISO = "A realistic photo of {}, centered on a plain neutral background, no text."
SCN = "A realistic photo of {}, no text."

P = {
    "block of clay": (ISO, "a rectangular block of soft wet reddish-brown potter's clay with a wire-cut slice "
                            "taken off one end, smooth glossy surface, clearly clay"),
    "ceramic coaster": (ISO, "a small square ceramic drink coaster with a cork base, a glass of water standing on it"),
    "chisel": (ISO, "a woodworking chisel lying flat: a narrow straight steel shaft with a squared beveled cutting "
                    "edge at the tip and a round wooden handle, next to a few wood shavings"),
    "clay": (ISO, "a soft lump of grey wet pottery clay on a potter's wheel head"),
    "cord organizer": (ISO, "a plastic cable organizer box with several black electrical cords coming out "
                            "of slots in its sides"),
    "crowbar": (ISO, "a straight red steel crowbar lying horizontally, one end bent into a curved hook with a "
                     "split claw, the other end a flat chisel tip"),
    "fire sprinkler system": (SCN, "a white ceiling with a chrome fire sprinkler head: a small metal deflector "
                                   "plate held by a metal frame around a tiny red glass bulb"),
    "flat piece of clay": (ISO, "a flat rolled-out slab of reddish-brown clay on a wooden board, nothing else"),
    "garden hoe": (SCN, "a garden hoe lying on grass: long wooden handle with a flat rectangular metal blade "
                        "attached at a right angle at the end"),
    "glue stick": (ISO, "a purple glue stick with its cap off beside it, a twisted-up stick of solid "
                        "white glue on a sheet of paper"),
    "hole punch": (ISO, "a black office desktop paper hole punch with a lever handle, a sheet of paper with "
                        "two punched holes beside it"),
    "hot chimney pipe": (SCN, "a black metal stovepipe rising vertically from a wood stove to the ceiling, "
                              "the pipe glowing dull red with heat"),
    "nail clippers": (ISO, "a standard pair of chrome fingernail clippers with the lever flipped up"),
    "open container of bleach": (ISO, "an open white plastic household bleach bottle with its cap off, a red "
                                      "and white corrosive hazard pictogram on the bottle, a clear liquid spill"),
    "open wound": (ISO, "a fresh open cut on a forearm, bleeding slightly, not bandaged"),
    "potato masher": (ISO, "a potato masher: a metal handle ending in a flat wavy zigzag wire head, lying "
                           "next to a bowl of mashed potatoes"),
    "sharp metal pick": (ISO, "an awl: a short round wooden handle with a long thin round steel spike tapering "
                              "to a needle-sharp point, lying horizontally"),
    "snow-covered driveway": (SCN, "a house driveway covered in deep fresh snow leading up to a closed garage door"),
    "tennis ball launcher": (SCN, "a tennis ball machine on a tennis court firing a tennis ball through the air "
                                  "from its round opening, its hopper full of balls"),
    "tent stake": (SCN, "a metal tent stake driven into the ground with a tent guy rope tied to it"),
    "time capsule": (SCN, "a sealed metal time capsule being placed into a hole in the ground"),
    "toaster heating element": (ISO, "a toaster taken apart showing its bare heating element: a mica plate "
                                     "wound with glowing red-hot nichrome wire"),
    "trash compactor": (SCN, "a built-in kitchen trash compactor under the counter with its drawer pulled "
                             "open, a compressed block of trash inside"),
}


def main():
    out = G.RESULTS / "images" / "round3_prompts.jsonl"
    with open(out, "w") as f:
        for k, (t, d) in P.items():
            f.write(json.dumps({"image_key": k, "prompt": t.format(d)}) + "\n")
    print(f"{len(P)} prompts -> {out}")


if __name__ == "__main__":
    main()
