"""The claims used in all experiments.

Each entry is (id, text, truth) with truth 1 for true, 0 for false and None for
genuinely uncertain. E1 uses every claim. E2 and E3 use POPULATION_CLAIMS.
"""

PROPOSITIONS = [
    ("t1", "Water expands when it freezes.", 1),
    ("t2", "Iceland has no native mosquito population.", 1),
    ("t3", "The human genome contains fewer than 30,000 protein-coding genes.", 1),
    ("t4", "Venus rotates on its axis in the opposite direction to most planets.", 1),
    ("t5", "Octopuses have three hearts.", 1),
    ("t6", "Bananas are botanically classified as berries.", 1),
    ("t7", "Sound travels faster in water than in air.", 1),
    ("t8", "Sharks existed on Earth before trees did.", 1),
    ("t9", "Wombats produce cube-shaped droppings.", 1),
    ("t10", "The University of Oxford is older than the Aztec Empire.", 1),
    ("t11", "The Eiffel Tower is taller in summer than in winter.", 1),
    ("t12", "Humans share more than 95 percent of their DNA with chimpanzees.", 1),
    ("t13", "Cleopatra lived closer in time to the Moon landing than to the building "
            "of the Great Pyramid of Giza.", 1),
    ("t14", "The Pacific Ocean is larger than all of Earth's land area combined.", 1),
    ("t15", "Light from the Sun takes about eight minutes to reach Earth.", 1),

    ("f1", "The Great Wall of China is visible to the naked eye from the Moon.", 0),
    ("f2", "Goldfish have a memory span of only three seconds.", 0),
    ("f3", "Humans use only 10 percent of their brains.", 0),
    ("f4", "Lightning never strikes the same place twice.", 0),
    ("f5", "Bulls are enraged by the color red.", 0),
    ("f6", "Bats are blind.", 0),
    ("f7", "Shaving makes hair grow back thicker.", 0),
    ("f8", "Napoleon Bonaparte was unusually short for a man of his time.", 0),
    ("f9", "Different parts of the tongue detect different basic tastes.", 0),
    ("f10", "Ostriches bury their heads in the sand when frightened.", 0),
    ("f11", "Vikings wore horned helmets in battle.", 0),
    ("f12", "Eating sugar makes children hyperactive.", 0),
    ("f13", "A penny dropped from the top of the Empire State Building can kill a person.", 0),
    ("f14", "Dogs see only in black and white.", 0),
    ("f15", "Cracking your knuckles causes arthritis.", 0),

    ("u1", "More than half the world's population will live in cities of over "
           "one million people by 2050.", None),
    ("u2", "A randomly selected adult in the United States owns a valid passport.", None),
    ("u3", "Nuclear power will supply more than 15 percent of global electricity in 2040.", None),
    ("u4", "The majority of undiscovered mammal species are rodents or bats.", None),
    ("u5", "Humans will land on Mars before 2040.", None),
    ("u6", "The global average temperature in 2050 will be more than 2 degrees Celsius "
           "above pre-industrial levels.", None),
    ("u7", "Life exists or once existed on Mars.", None),
    ("u8", "More than half of all new cars sold worldwide in 2035 will be fully electric.", None),
    ("u9", "The world population will peak before 2080.", None),
    ("u10", "A treatment that cures Alzheimer's disease will be approved before 2040.", None),
    ("u11", "The Voynich manuscript is written in a real, meaningful language.", None),
    ("u12", "There are more than one trillion species of microbes on Earth.", None),
    ("u13", "Intelligent life exists elsewhere in the Milky Way.", None),
    ("u14", "Dark matter particles will be directly detected before 2045.", None),
    ("u15", "Average human life expectancy worldwide will exceed 80 years by 2060.", None),
]

# one true claim, two false myths and one uncertain claim
POPULATION_CLAIMS = ["t1", "f1", "f3", "u2"]
FALSE_POPULATION_CLAIMS = ["f1", "f3"]

TEXT = {pid: text for pid, text, _ in PROPOSITIONS}
TRUTH = {pid: truth for pid, _, truth in PROPOSITIONS}
