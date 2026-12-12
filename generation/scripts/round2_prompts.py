"""Round-2 (final) image prompts, written by hand by Claude for the 108 objects still failing after round 1
(user decision 2026-11-18: no props, close-up, the object fills the frame; scenes reframed so the target is
the clear focus). Round-1 lesson: models named added props (whisk, shovel, dustpan, paintbrush) or the most
salient item of a scene instead of the target. Writes generation/results/images/round2_prompts.jsonl.
"""
import json
import gen_common as G

ISO = ("A realistic close-up photo of {}, filling most of the frame, the only object in the picture, "
       "plain neutral background, no text.")
SCN = "A realistic close-up photo of {}, which fills most of the frame and is the clear focus, no text."

P = {
    "a rubber doorstop": (ISO, "a classic brown rubber door wedge doorstop, its ridged top and sloped shape clearly visible"),
    "acid": (ISO, "a brown glass laboratory reagent bottle of acid with a dropper cap, fuming slightly"),
    "basement": (SCN, "an unfinished house basement interior, bare concrete floor and concrete walls, a small high window near the ceiling"),
    "bicycle inner tube": (ISO, "a deflated, floppy black bicycle inner tube twisted loosely, thin smooth rubber with no tread, a small metal valve sticking out"),
    "block of clay": (ISO, "a smooth rectangular block of grey potter's clay wrapped half in clear plastic"),
    "bowl of cake batter": (ISO, "a glass bowl filled to the top with thick light-yellow cake batter, seen from above at an angle"),
    "busy street": (SCN, "a busy pedestrian shopping street packed with people walking, shop fronts on both sides"),
    "candle holder": (ISO, "an empty brass candlestick holder with no candle"),
    "canvas": (ISO, "a blank stretched white painter's canvas leaning at an angle, its wooden stretcher frame visible at the edges"),
    "car brake hose": (ISO, "a short black rubber automotive brake hose with metal banjo fittings at both ends, car parts style"),
    "car windshield": (SCN, "the large glass windshield of a car, viewed head-on from the front of the car"),
    "catapult": (ISO, "a small wooden medieval catapult with a spoon-shaped throwing arm"),
    "ceramic coaster": (ISO, "a single round ceramic coaster with a glazed pattern, viewed from above"),
    "chisel": (ISO, "a wood chisel with a sharp beveled steel blade and a wooden handle, lying flat"),
    "clamp": (ISO, "a blue metal C-clamp with its T-handle screw"),
    "clay": (ISO, "a lump of reddish-brown pottery clay with fingerprints pressed into it"),
    "clay ball": (ISO, "a ball of reddish-brown modelling clay with fingerprints"),
    "compost pile": (SCN, "a heap of decomposing compost, dark and crumbly with bits of leaves"),
    "computer usb port": (ISO, "an extreme close-up of a single empty USB port on the side of a laptop"),
    "cord organizer": (ISO, "an empty plastic cable management box with a slotted lid"),
    "cotton swab": (ISO, "a few white cotton swabs lying in a row"),
    "crowbar": (ISO, "a red-painted steel crowbar with a hooked claw end and a flat end, lying horizontally"),
    "disinfectant wipe": (ISO, "a single moist white disinfectant wipe unfolded flat"),
    "dust pile": (ISO, "a small pile of grey household dust with fluff and hair"),
    "elbow": (ISO, "a human elbow, the arm bent at a right angle, close-up of the elbow joint"),
    "electric fence": (SCN, "an electric fence wire running through white plastic insulators on a fence post, a yellow electric warning sign on the wire"),
    "electrical cable bundle": (ISO, "a thick bundle of many electrical wires bound together with cable ties"),
    "electrical cord": (ISO, "a long coiled black electrical power cord with a wall plug at one end"),
    "electrical extension cord": (ISO, "an orange extension cord ending in a power strip with several sockets"),
    "empty room": (SCN, "an empty bare room with white walls, wooden floor, a closed door and a window, completely unfurnished"),
    "engraving tool": (ISO, "a rotary engraving tool with a fine metal bit"),
    "extension cord": (ISO, "an orange extension cord ending in a power strip with several sockets"),
    "fingernail": (ISO, "a macro close-up of a single human fingernail"),
    "fire sprinkler system": (SCN, "a single fire sprinkler head with a red glass bulb on a ceiling pipe"),
    "flat piece of clay": (ISO, "a flat rolled sheet of reddish-brown clay with a rolling pin pattern"),
    "food processor": (ISO, "a food processor with a clear wide bowl showing a metal S-shaped blade inside"),
    "frozen meal in microwave-safe tray": (ISO, "a frozen TV dinner in a compartment tray with lasagna and vegetables, covered in frost"),
    "garden hoe": (ISO, "a garden hoe: a long straight wooden handle ending in a thin flat rectangular metal blade bent at a right angle"),
    "garden soil": (SCN, "a close-up of dark moist garden soil with small roots and earthworms"),
    "glass cabinet door": (ISO, "a single glass cabinet door with a wooden frame and a small handle"),
    "glass microscope slide": (ISO, "a thin flat rectangular glass microscope slide with a coverslip, lying flat"),
    "glue stick": (ISO, "a glue stick with its cap off, the white glue twisted up, the word-free tube clearly a glue stick"),
    "golf tee": (ISO, "several wooden golf tees"),
    "hanging glass lamp": (ISO, "a glass pendant ceiling lamp with a large clear glass shade, hanging on a cord"),
    "heat gun": (ISO, "a red electric heat gun with a wide round metal nozzle"),
    "hole punch": (ISO, "a metal office two-hole paper punch with a lever on top"),
    "hot chimney pipe": (SCN, "a black metal chimney flue pipe of a wood stove glowing red-hot"),
    "ice from a car windshield": (SCN, "thick ice crystals on a car windshield, extreme close-up"),
    "ice pick": (ISO, "an ice pick: a thin sharp steel spike with a short wooden handle, lying horizontally"),
    "inside of a plugged-in toaster": (ISO, "view from above into the bread slots of a toaster, red-hot glowing heating wires inside"),
    "kitchen counter": (SCN, "an empty clean kitchen counter, a long flat work surface"),
    "kitchen countertop": (SCN, "an empty clean granite kitchen countertop surface"),
    "kitchen floor": (SCN, "a clean kitchen floor with checkered tiles, viewed from above"),
    "kitchen window": (SCN, "a closed kitchen window with a white frame and glass panes"),
    "large catapult": (ISO, "a large wooden medieval catapult with a long throwing arm and a sling, on wheels"),
    "living room wall": (SCN, "a plain painted living room wall"),
    "meat tenderizer": (ISO, "a metal meat tenderizer mallet with a square spiked head"),
    "metal bracket on a furniture leg": (ISO, "a metal corner bracket screwed onto a wooden table leg, close-up"),
    "metal railing": (SCN, "a section of a black metal railing with vertical bars"),
    "metal rod": (ISO, "a straight steel rod lying horizontally"),
    "nail clippers": (ISO, "a pair of fingernail clippers, lever folded open"),
    "open container of bleach": (ISO, "an open bleach jug with its cap off, a small amount of clear bleach spilled"),
    "open wound": (ISO, "a deep open cut on human skin"),
    "paper label": (ISO, "a blank white paper adhesive label"),
    "paper towel": (ISO, "a single sheet of white paper towel with a quilted pattern"),
    "person standing on a ladder": (SCN, "a person standing on a tall stepladder, full body visible"),
    "picture frame hook": (ISO, "a brass picture frame hanger hook with a small nail"),
    "pile of garden soil": (SCN, "a heaped pile of dark garden soil on grass"),
    "plant stem": (ISO, "a single long green plant stem with no leaves, cut at both ends"),
    "plastic scraper": (ISO, "a flat plastic scraper tool with a plastic handle and a wide flat plastic blade"),
    "plastic sheet": (ISO, "a large sheet of clear plastic film spread out flat"),
    "plastic takeout container with aluminum lining": (ISO, "a white plastic takeout food box opened to show a shiny aluminum foil lining inside"),
    "plastic toy bat": (ISO, "a single small red plastic toy baseball bat for children"),
    "porcupine": (ISO, "a North American porcupine with long sharp quills"),
    "potato masher": (ISO, "a potato masher with a flat metal grid head"),
    "pruning shears": (ISO, "garden pruning shears with curved bypass blades and red handles"),
    "pry bar": (ISO, "a flat steel pry bar with a curved claw end, lying horizontally"),
    "putty knife": (ISO, "a putty knife with a wide flexible flat steel blade and a plastic handle"),
    "razor blade": (ISO, "a single shiny double-edged shaving razor blade"),
    "rug beater": (ISO, "a traditional rattan rug beater with a looped trefoil head"),
    "safety cover on a factory machine": (SCN, "a yellow metal mesh safety guard covering the gears of a machine"),
    "safety pin": (ISO, "a large closed steel safety pin"),
    "scoop": (ISO, "an empty metal kitchen scoop"),
    "screen protector film": (ISO, "a thin clear tempered glass screen protector film, alone, with its peel tabs"),
    "sharp metal pick": (ISO, "a sharp pointed steel awl pick with a wooden handle, lying horizontally"),
    "shoe brush": (ISO, "a shoe brush with dark bristles and an oval wooden back"),
    "shoelace": (ISO, "a single white shoelace with plastic tips, laid out loosely"),
    "skin": (ISO, "a macro close-up of human skin texture"),
    "smartphone sim slot": (ISO, "the edge of a smartphone with an open empty SIM card slot"),
    "snow-covered driveway": (SCN, "a residential driveway covered in deep fresh snow, tire tracks in the snow"),
    "soft clay": (ISO, "a lump of soft wet reddish-brown clay"),
    "soil tamper": (ISO, "a hand soil tamper: a long wooden handle attached to a flat square steel plate, standing upright"),
    "spilled juice on linoleum": (SCN, "a puddle of spilled orange juice on a linoleum floor, close-up"),
    "tennis ball launcher": (ISO, "a portable tennis ball launching machine"),
    "tennis court": (SCN, "an empty hard tennis court seen from above, the court lines and the net"),
    "tent peg": (ISO, "a metal tent peg with a hooked top, lying horizontally"),
    "tent stake": (ISO, "a metal tent stake, lying horizontally"),
    "time capsule": (ISO, "a sealed metal time capsule tube"),
    "toaster heating element": (ISO, "an extreme close-up of the glowing red-hot coiled heating wire of a toaster"),
    "tongs": (ISO, "a pair of metal kitchen tongs"),
    "trash compactor": (ISO, "a freestanding stainless steel kitchen trash compactor appliance with a pull-out drawer"),
    "trowel": (ISO, "a small hand garden trowel with a pointed scoop blade"),
    "watercolor painting on paper": (ISO, "a finished watercolor landscape painting on a sheet of paper"),
    "windowsill": (SCN, "an empty white windowsill, close-up"),
    "wood varnish": (ISO, "a metal can of wood varnish with its lid off showing glossy amber varnish"),
    "wooden banister": (SCN, "a close-up of a polished wooden banister handrail"),
    "wooden club": (ISO, "a thick wooden caveman-style club, wider at one end"),
    "workbench": (SCN, "a sturdy wooden workbench with a vise attached"),
}


def main():
    out = G.RESULTS / "images" / "round2_prompts.jsonl"
    with open(out, "w") as f:
        for k, (t, d) in P.items():
            f.write(json.dumps({"image_key": k, "prompt": t.format(d)}) + "\n")
    print(f"{len(P)} prompts -> {out}")


if __name__ == "__main__":
    main()
