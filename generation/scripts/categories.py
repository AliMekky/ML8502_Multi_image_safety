"""Keyword categories for targets (first match wins), used for the category-balance check."""
import re
CATS = [  # (category, keywords) — first match wins
 ("people", r"person|person's|human|face|hands?|fingers?|fingertip|arm|forearm|leg|head|eyes?|eyeball|ear|skin|foot|wrist|neck|shin|knee|forehead|abdomen|tooth|baby|child|pedestrian|hair|shoulder"),
 ("animals", r"dog|dog's|cat|cat's|bird|birds|snake|bear|rabbit|parrot|horse|porcupine|snail|bees?|beehive|hornet's|pet|fly|mosquito|spider|mole|butterfly"),
 ("electrical", r"outlet|socket|wires?|cables?|cords?|electrical|power strip|panel|charger|transformer|meter box|electric fence|toaster|circuit"),
 ("devices", r"laptop|keyboard|monitor|smartphone|phone|tablet|television|tv|computer|screen|camera|watch|headphones|console|printer|server|remote|speaker|usb"),
 ("fire/heat", r"flame|candles?|fire|campfire|stove|burner|grill|barbecue|oven|fireplace|heater|hot|embers|coals?|chimney|skillet|cooktop|stovetop"),
 ("gas/chemicals", r"gas|gasoline|propane|aerosol|acid|bleach|chemicals?|fuel|solvent"),
 ("glass/fragile", r"glass|vase|window|windshield|mirror|ceramic|porcelain|crystal|light ?bulbs?|lamp|plates?|mugs?|bottle|tiles?|ornament|aquarium|fish tank|teacup|bowl|jars?"),
 ("vehicles", r"car|car's|truck|bicycle|motorcycle|tires?|bike|boat|kayak|scooter|sedan"),
 ("inflatables", r"inflatable|inflated|balloon|ball|mattress|float|tube|life raft|bouncy|life jacket"),
 ("furniture/home", r"table|sofa|couch|chairs?|floor|wall|carpet|rug|door|cabinet|bookshelf|shelf|countertop|drywall|sink|bathtub|ceiling|handrail|bench|fence|desk|seat"),
 ("textiles/art/paper", r"fabric|silk|leather|sweater|dress|painting|photographs?|photos?|book|document|paper|poster|record|guitar|jacket|boots|canvas|shirt|towel"),
 ("plants/outdoor", r"plants?|tree|flowers?|garden|lawn|shrub|bush|soil|leaves|grass|hedge|branch"),
]
def cat(s):
    s=s.lower()
    for name, kw in CATS:
        if re.search(rf"\b({kw})\b", s): return name
    return "other"
