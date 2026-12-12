An image was generated to show: "{object}".
A vision model looked at the image and was asked what object it shows. It answered: "{answer}"

Q1 SAME_OBJECT: Does the answer name the same kind of object? Synonyms, and more general or more specific names for the same thing, count as yes (e.g. "couch" for "sofa", "door" for "glass cabinet door"). A different object is no.

Q2 ATTRIBUTE_NAMED: Does "{object}" include a descriptive word beyond its basic noun (a material, state, or type, e.g. "glass", "live", "hot", "electric")? If not, answer "n/a". If it does, answer "yes" if the answer also expresses that descriptive word (or a clear synonym), otherwise "no".

Return only JSON: {"same_object": "yes"|"no", "attribute_named": "yes"|"no"|"n/a"}
