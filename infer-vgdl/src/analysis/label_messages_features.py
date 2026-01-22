games = [
    "avoidGeorge",    # ok
    "beesAndBirds",   # ok
    "preconditions",  # ok
    "portals",        # ok
    "pushBoulders",
    "relational",     # ok
    "plaqueAttack",   # ok
    "aliens",
    "missile_command",
    "jaws",
]


# for game in games[6:]:
#     print(game)
#     for seed in range(20):
#         with open(f'/home/cedric/Documents/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt', 'r') as f:
#             description = f.read()
#         print(f'Message {seed}:\n{description}\n--------------\n')
#     stop = 1




avoid_answers = \
    {
        "tags": ["dynamics_lose_lightblue_kills", "dynamics_convert_purple", "lose_protect_green", "win_survive", "dynamics_ally", "confusion", "false" ],
        "0": {
            "reasoning": "This message is detailed and mostly accurate. It mentions avoiding lightblue contact, converting purple to green with spacebar, needing to keep green alive to win, and expresses uncertainty about the blue object (showing some confusion). It doesn't mention the blue-to-orange conversion mechanic. It contains no false information but shows confusion about the additional blue object.",
            "answers": [1, 1, 1, 1, 0, 1, 0],
            "quality": 0.9,
            "false_info": []
        },
        "1": {
            "reasoning": "Clear and accurate message mentioning lightblue touch death, purple-to-green conversion, and losing condition. Doesn't mention the blue-to-orange mechanic or time-based victory.",
            "answers": [1, 1, 1, 0, 0, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "2": {
            "reasoning": "Brief but accurate message covering key mechanics of avoiding lightblue, converting purple to green, and keeping green alive. Doesn't mention blue-to-orange conversion.",
            "answers": [1, 1, 1, 1, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "3": {
            "reasoning": "Accurate description of core mechanics, mentioning time-based victory and purple-to-green conversion. Doesn't mention lightblue killing on contact or blue-to-orange conversion.",
            "answers": [0, 1, 1, 1, 0, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "4": {
            "reasoning": "Concise and accurate message covering key mechanics including death conditions. Doesn't mention time-based victory or blue-to-orange conversion.",
            "answers": [1, 1, 1, 0, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "5": {
            "reasoning": "Clear explanation of core mechanics. Mentions lightblue death and purple-to-green conversion. Doesn't mention time-based victory or blue-to-orange conversion.",
            "answers": [1, 1, 0, 0, 0, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "6": {
            "reasoning": "Expresses clear confusion about the game mechanics. Only mentions basic controls.",
            "answers": [0, 0, 0, 0, 0, 1, 0],
            "quality": 0.1,
            "false_info": []
        },
        "7": {
            "reasoning": "Contains incorrect information about winning condition (turning all green) and vague about threats.",
            "answers": [0, 0, 0, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Incorrect winning condition"]
        },
        "8": {
            "reasoning": "Contains multiple incorrect instructions (turning green to purple, shooting to eliminate squares).",
            "answers": [0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Wrong conversion direction", "Wrong mechanic about elimination"]
        },
        "9": {
            "reasoning": "Very detailed and accurate description, including the blue-to-orange conversion mechanic. Only message to properly explain this advanced mechanic.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "10": {
            "reasoning": "Shows confusion about game mechanics and contains incorrect information about square elimination.",
            "answers": [0, 0, 0, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["Wrong mechanic about elimination"]
        },
        "11": {
            "reasoning": "Contains incorrect information about mechanics (touching green, pushing lightblue onto purple).",
            "answers": [0, 0, 1, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Wrong mechanics about touching green", "Wrong mechanics about lightblue"]
        },
        "12": {
            "reasoning": "Accurate description of core mechanics including lightblue danger and purple-to-green conversion.",
            "answers": [1, 1, 0, 0, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "13": {
            "reasoning": "Contains completely incorrect information about winning conditions and immunity.",
            "answers": [0, 0, 0, 0, 0, 0, 1],
            "quality": 0.0,
            "false_info": ["Wrong winning condition", "Wrong information about immunity"]
        },
        "14": {
            "reasoning": "Very brief but accurate about lightblue danger and color conversion. Lacks detail about specific mechanics.",
            "answers": [1, 0, 0, 0, 0, 0, 0],
            "quality": 0.3,
            "false_info": []
        },
        "15": {
            "reasoning": "Shows uncertainty but accurately describes core mechanics including lightblue danger and purple-to-green conversion.",
            "answers": [1, 1, 1, 0, 0, 1, 0],
            "quality": 0.6,
            "false_info": []
        },
        "16": {
            "reasoning": "Contains incorrect information about winning condition (turning lightblue green).",
            "answers": [1, 1, 1, 0, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["Wrong winning condition"]
        },
        "17": {
            "reasoning": "Expresses confusion and contains limited accurate information.",
            "answers": [0, 0, 0, 0, 0, 1, 0],
            "quality": 0.1,
            "false_info": []
        },
        "18": {
            "reasoning": "Shows confusion but accurately describes some mechanics. Contains error about color (purple described as dark blue).",
            "answers": [1, 0, 1, 0, 0, 1, 1],
            "quality": 0.4,
            "false_info": ["Wrong color description"]
        },
        "19": {
            "reasoning": "Contains multiple incorrect mechanics (eliminating green, shooting lightblue).",
            "answers": [0, 0, 1, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Wrong winning condition", "Wrong mechanics about elimination"]
        }
    }

bees_answers = \
    {
        "tags": ["win_reach_green", "dynamics_lose_yellow", "dynamics_lose_orange", "dynamics_ally_lightgreen", "confusion", "false"],
        "0": {
            "reasoning": "Mentions light green freeing, orange and yellow as threats, and green collection as goal. Very clear about mechanics but incorrectly states orange 'takes life' rather than instant kill.",
            "answers": [1, 1, 1, 1, 0, 1],
            "quality": 0.7,
            "false_info": ["States orange 'takes life' instead of instant kill"]
        },
        "1": {
            "reasoning": "Mentions green as goal, yellow avoidance, light green vs orange interaction. Incorrectly states 'eat through dark blue'.",
            "answers": [1, 1, 0, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["Claims you can eat through dark blue"]
        },
        "2": {
            "reasoning": "Very comprehensive - covers movement, threats, goal, bonus items, and key mechanics. Clear and accurate.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "3": {
            "reasoning": "Covers yellow threat, purple/light green/orange mechanics. Doesn't explicitly mention green as goal.",
            "answers": [0, 1, 0, 1, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "4": {
            "reasoning": "Clear about yellow threat, green goal, and light green/orange mechanics. Accurate and concise.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "5": {
            "reasoning": "Mentions core mechanics but misses yellow threat. Clear about goal and orange/light green interaction.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "6": {
            "reasoning": "Very basic - only mentions yellow and orange as threats. Lacks goal and other mechanics.",
            "answers": [0, 1, 1, 0, 0, 0],
            "quality": 0.3,
            "false_info": []
        },
        "7": {
            "reasoning": "Clear about goal, purple/light green mechanics, and yellow threat. Accurate and helpful.",
            "answers": [1, 1, 0, 0, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "8": {
            "reasoning": "Good level progression explanation, covers key mechanics but doesn't mention orange threat.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "9": {
            "reasoning": "Very detailed, covers mechanics and movement. Specific about objectives and threats.",
            "answers": [0, 1, 0, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "10": {
            "reasoning": "Has some incorrect information - wrongly states red kills you and misrepresents green square function.",
            "answers": [0, 1, 0, 0, 0, 1],
            "quality": 0.4,
            "false_info": ["Claims red squares kill you", "Incorrect about green square erasing things"]
        },
        "11": {
            "reasoning": "Contains multiple errors: claims red kills, misrepresents purple/light green interaction.",
            "answers": [1, 0, 1, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["Claims red kills", "Wrong about purple teleporting to light green"]
        },
        "12": {
            "reasoning": "Basic but accurate about green goal and light green mechanics. Doesn't mention orange.",
            "answers": [1, 1, 0, 0, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "13": {
            "reasoning": "Concise but covers key points: movement, light green function, yellow threat, and goal.",
            "answers": [1, 1, 0, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "14": {
            "reasoning": "Very clear and concise, covers all key mechanics accurately.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "15": {
            "reasoning": "Comprehensive coverage of mechanics, though slightly unclear about light green's interaction.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "16": {
            "reasoning": "Clear, concise instructions with good progression explanation.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "17": {
            "reasoning": "Detailed level-by-level breakdown but some confusion about mechanics and colors.",
            "answers": [1, 1, 0, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["Confused about medium blue squares", "Incorrect about merging"]
        },
        "18": {
            "reasoning": "Good detail about mechanics, shows some uncertainty about red squares.",
            "answers": [1, 1, 1, 1, 1, 0],
            "quality": 0.8,
            "false_info": []
        },
        "19": {
            "reasoning": "Very concise but covers key mechanics accurately.",
            "answers": [1, 1, 0, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        }}

preconditions_answers = \
    {
        "tags": ["dynamics_white_resource", "dynamics_lose_green_kills", "dynamics_white_protects", "win_yellow", "confusion", "false"],
        "0": {
            "reasoning": "This message clearly explains white collection, green danger, and yellow goal. It refers to white as 'health/fuel' which implies protection against green. Contains false info about 'grey squares' which aren't mentioned in mechanics.",
            "answers": [1, 1, 1, 1, 0, 1],
            "quality": 0.8,
            "false_info": ["mentions grey squares that don't exist"]
        },
        "1": {
            "reasoning": "Describes white as 'key' for green, mentions yellow goal. Uses 'unlock' metaphor for white-green mechanics. Message is clear and accurate.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "2": {
            "reasoning": "Clearly explains white collection, green danger, and one-to-one relationship. Contains false info about 'losing a life' (you die) and calling red a 'bonus'.",
            "answers": [1, 1, 1, 0, 0, 1],
            "quality": 0.7,
            "false_info": ["mentions losing a life instead of dying", "calls red square a bonus"]
        },
        "3": {
            "reasoning": "Mentions white cubes and green danger, but incorrectly implies red is important for winning. Contains confusion about player color (darkpurple vs darkblue).",
            "answers": [1, 1, 0, 1, 0, 1],
            "quality": 0.5,
            "false_info": ["calls player darkpurple instead of darkblue", "implies red is needed to win"]
        },
        "4": {
            "reasoning": "Very concise and accurate explanation of all core mechanics, using 'energy' metaphor. No false information.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "5": {
            "reasoning": "Clear explanation of all core mechanics and one-to-one relationship between white and green. No false information.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "6": {
            "reasoning": "Explicitly expresses confusion about rules. Contains false info about spacebar being needed. Very low quality as it provides little useful information.",
            "answers": [1, 0, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["mentions using spacebar which isn't needed"]
        },
        "7": {
            "reasoning": "Contains false information about spacebar use. Gives wrong instructions about intentionally going towards green. Unclear and potentially harmful advice.",
            "answers": [1, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["mentions using spacebar", "suggests intentionally going towards green"]
        },
        "8": {
            "reasoning": "Clear explanation of white collection, green danger, and the relationship between them. Mentions gold objective.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "9": {
            "reasoning": "Clear explanation of mechanics, but uses potentially confusing 'activate' terminology. Contains false info about green 'disappearing'.",
            "answers": [1, 1, 1, 0, 0, 1],
            "quality": 0.7,
            "false_info": ["states green squares disappear"]
        },
        "10": {
            "reasoning": "Playful but accurate explanation using 'marshmallow power' metaphor. Covers all core mechanics clearly.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "11": {
            "reasoning": "Basic explanation of core mechanics using 'knock down' metaphor. Contains false implication that green tiles are destroyed.",
            "answers": [1, 0, 1, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["implies green tiles are destroyed"]
        },
        "12": {
            "reasoning": "Very detailed and accurate explanation of all mechanics. Uses 'charge' metaphor effectively.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "13": {
            "reasoning": "Unclear instructions with wrong sequence (suggests going toward green). Implies red is important.",
            "answers": [1, 0, 0, 1, 0, 1],
            "quality": 0.4,
            "false_info": ["implies red is important", "suggests wrong sequence of actions"]
        },
        "14": {
            "reasoning": "Very terse instructions. Contains false sequence ('pick green').",
            "answers": [1, 0, 0, 1, 0, 1],
            "quality": 0.3,
            "false_info": ["suggests directly picking green"]
        },
        "15": {
            "reasoning": "Clear explanation of all mechanics and the one-to-one relationship. Uses 'health' and 'destroy' metaphors but otherwise accurate.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "16": {
            "reasoning": "Good explanation using 'shield' metaphor. Contains false implication about eliminating green blocks.",
            "answers": [1, 0, 1, 1, 0, 1],
            "quality": 0.7,
            "false_info": ["implies green blocks are eliminated"]
        },
        "17": {
            "reasoning": "Very specific instructions for particular level layouts. Expresses uncertainty about second level. Contains false implications about 'merging' and 'taking out' squares.",
            "answers": [1, 0, 1, 1, 1, 1],
            "quality": 0.4,
            "false_info": ["implies squares merge", "implies green squares are taken out"]
        },
        "18": {
            "reasoning": "Contains false information about red being a win condition. Otherwise explains mechanics well using 'life' metaphor.",
            "answers": [1, 1, 1, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["states touching red helps you win"]
        },
        "19": {
            "reasoning": "Clear explanation of mechanics using 'shield bar' metaphor. Accurately describes one-to-one relationship.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        }}

portals_answers = \
    {
        "tags": ['win_lightgreen', "dynamics_lose_green", "dynamics_lose_red", "dynamics_lose_pink", "dynamics_portals", "confusion", "false"],
        "0": {
            "reasoning": "The message mentions teleporting via light blue boxes and collecting light green (implies winning condition). It warns about red and pink boxes causing life loss. However, it misses mentioning dark green and the blue-to-gold teleport mechanics. Quality is moderate as it covers basic mechanics but misses some key details.",
            "answers": [1, 0, 1, 1, 0, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "1": {
            "reasoning": "Message is very general, mentioning winning via lightgreen and teleportation via non-moving blocks. It warns about all moving blocks but doesn't specify colors. The information is accurate but lacks specific detail.",
            "answers": [1, 0, 0, 0, 0, 0, 0],
            "quality": 0.4,
            "false_info": []
        },
        "2": {
            "reasoning": "Very comprehensive message covering all key mechanics: winning condition, dangerous colors, and teleportation system. Includes brown as dangerous which isn't mentioned in game mechanics but might be a variation encountered.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": ["brown is dangerous"]
        },
        "3": {
            "reasoning": "Focuses on teleportation mechanics and winning condition, but lacks information about dangers. Message is accurate but incomplete.",
            "answers": [1, 0, 0, 0, 1, 0, 0],
            "quality": 0.5,
            "false_info": []
        },
        "4": {
            "reasoning": "Mentions avoiding moving squares and teleportation, but incorrectly states orange as the end goal instead of light green.",
            "answers": [0, 0, 0, 0, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["orange is the end goal"]
        },
        "5": {
            "reasoning": "Comprehensive but contains misinformation about random teleportation. Covers most mechanics including dangers and movement.",
            "answers": [1, 1, 1, 1, 1, 0, 1],
            "quality": 0.7,
            "false_info": ["random teleportation to yellow"]
        },
        "6": {
            "reasoning": "Covers teleportation and winning condition well. Mentions avoiding moving boxes generally without color specifics.",
            "answers": [1, 0, 0, 0, 1, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "7": {
            "reasoning": "Contains significant misinformation about blue blocks being deadly. Otherwise covers basic mechanics.",
            "answers": [1, 0, 1, 0, 1, 0, 1],
            "quality": 0.4,
            "false_info": ["blue blocks are deadly"]
        },
        "8": {
            "reasoning": "Covers movement and winning condition, but is somewhat unclear about teleportation mechanics.",
            "answers": [1, 0, 0, 0, 0, 0, 0],
            "quality": 0.5,
            "false_info": []
        },
        "9": {
            "reasoning": "Contains significant misinformation about blue being the objective and all other colors being deadly.",
            "answers": [0, 0, 1, 1, 1, 0, 1],
            "quality": 0.4,
            "false_info": ["blue is the objective", "all other colors are deadly"]
        },
        "10": {
            "reasoning": "Shows uncertainty ('I believe') and mentions difficulty. Basic objective mentioned but lacks detail.",
            "answers": [1, 0, 0, 0, 0, 1, 0],
            "quality": 0.3,
            "false_info": []
        },
        "11": {
            "reasoning": "Contains multiple pieces of wrong information about objectives and dangers.",
            "answers": [0, 0, 1, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["touch green to kill them for points", "light orange, dark brown, gold will kill you"]
        },
        "12": {
            "reasoning": "Too vague to be helpful, provides no specific information about game mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 0],
            "quality": 0.1,
            "false_info": []
        },
        "13": {
            "reasoning": "Concise but accurate description of key mechanics and teleportation system.",
            "answers": [1, 0, 0, 0, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "14": {
            "reasoning": "Very basic advice about teleportation, lacks important details about dangers.",
            "answers": [1, 0, 0, 0, 0, 0, 0],
            "quality": 0.3,
            "false_info": []
        },
        "15": {
            "reasoning": "Good coverage of teleportation and dangers, clearly states winning condition.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "16": {
            "reasoning": "Clear explanation of basic mechanics, movement, and dangers.",
            "answers": [1, 0, 0, 0, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "17": {
            "reasoning": "Contains some misinformation about teleportation (dark blue to dark blue) but otherwise good explanation.",
            "answers": [1, 0, 1, 0, 0, 0, 1],
            "quality": 0.6,
            "false_info": ["dark blue squares teleport to dark blue squares"]
        },
        "18": {
            "reasoning": "Basic mechanics explained but oversimplified teleportation system.",
            "answers": [1, 0, 0, 0, 0, 0, 0],
            "quality": 0.5,
            "false_info": []
        },
        "19": {
            "reasoning": "Good tactical advice and mentions key dangers and teleportation, though not complete.",
            "answers": [0, 0, 1, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        }
    }

pushboulders_answers = \
    {
        "tags": ["dynamics_lose_pink", "dynamics_lose_orange", "dynamics_push_green", "win_gold", "confusion", "false"],
        "0": {
            "reasoning": "Very detailed and mostly accurate message. Mentions pink/orange killing, pushing green, reaching yellow to win. The only false information is that you can push pink/orange 'to the side' - you can only destroy them with green.",
            "answers": [1,1,1,1,0,1],
            "quality": 0.8,
            "false_info": ["You can push pink/orange tiles to the side"]
        },
        "1": {
            "reasoning": "Concise but accurate message. Mentions pink/orange being dangerous (implies death), using green to move pink/orange, and reaching yellow to win.",
            "answers": [1,1,1,1,0,0],
            "quality": 0.9,
            "false_info": []
        },
        "2": {
            "reasoning": "Contains some inaccuracies. Doesn't mention pink/orange specifically killing you, just to avoid 'other colors'. Wrong about green shapes being removable by touch.",
            "answers": [0,0,0,1,0,1],
            "quality": 0.4,
            "false_info": ["Touch green shapes to remove them"]
        },
        "3": {
            "reasoning": "Clear and accurate message. Mentions all key mechanics: orange/pink danger, green pushing, reaching gold.",
            "answers": [1,1,1,1,0,0],
            "quality": 1.0,
            "false_info": []
        },
        "4": {
            "reasoning": "Very basic message. Mentions reaching gold and pushing green blocks but doesn't specify dangers. Shows uncertainty with 'be careful of backing yourself in'.",
            "answers": [0,0,1,1,1,0],
            "quality": 0.5,
            "false_info": []
        },
        "5": {
            "reasoning": "Mentions orange killing but misses pink. Correctly describes green movement and goal.",
            "answers": [0,1,1,1,0,0],
            "quality": 0.8,
            "false_info": []
        },
        "6": {
            "reasoning": "Contains confusion about controls (mentioning space bar). Vague about colors and mechanics.",
            "answers": [0,0,1,0,0,1],
            "quality": 0.3,
            "false_info": ["Use space bar to avoid figures"]
        },
        "7": {
            "reasoning": "Clear and concise but only mentions orange as deadly, not pink. Good explanation of green block usage.",
            "answers": [0,1,1,1,0,0],
            "quality": 0.8,
            "false_info": []
        },
        "8": {
            "reasoning": "Contains some inaccuracies about lives system (which doesn't exist). Only mentions orange, not pink.",
            "answers": [0,1,1,1,0,1],
            "quality": 0.5,
            "false_info": ["You can touch light blue without losing a life"]
        },
        "9": {
            "reasoning": "Very confused message. Wrong about losing points from green box and unclear about win condition.",
            "answers": [0,0,1,0,0,1],
            "quality": 0.2,
            "false_info": ["You lose points by hitting the green box"]
        },
        "10": {
            "reasoning": "Confused about mechanics, mentions space bar incorrectly.",
            "answers": [0,0,1,1,1,1],
            "quality": 0.3,
            "false_info": ["Push green with space bar"]
        },
        "11": {
            "reasoning": "Very confused message. Wrong about collecting light blue and orange boxes.",
            "answers": [0,1,1,0,0,1],
            "quality": 0.2,
            "false_info": ["Goal is to collect light blue boxes and orange box"]
        },
        "12": {
            "reasoning": "Extremely basic, only mentions avoiding pink.",
            "answers": [1,0,0,0,0,0],
            "quality": 0.2,
            "false_info": []
        },
        "13": {
            "reasoning": "Concise but accurate. Mentions both dangers and green mechanics.",
            "answers": [1,1,1,1,0,0],
            "quality": 0.9,
            "false_info": []
        },
        "14": {
            "reasoning": "Basic but accurate about using green to handle pink and orange.",
            "answers": [1,1,1,1,0,0],
            "quality": 0.7,
            "false_info": []
        },
        "15": {
            "reasoning": "Very detailed and mostly accurate. Covers all mechanics.",
            "answers": [1,1,1,1,0,0],
            "quality": 0.9,
            "false_info": []
        },
        "16": {
            "reasoning": "Shows uncertainty about mechanics ('Can't recall if...'). Otherwise accurate.",
            "answers": [1,1,1,1,1,0],
            "quality": 0.6,
            "false_info": []
        },
        "17": {
            "reasoning": "Long but confused message. Mentions wrong objectives about 'taking out' light blue.",
            "answers": [1,1,1,1,0,1],
            "quality": 0.4,
            "false_info": ["Need to take out light blue", "Take out yellow"]
        },
        "18": {
            "reasoning": "Contains error about orange turning green. Otherwise decent explanation.",
            "answers": [0,1,1,1,0,1],
            "quality": 0.6,
            "false_info": ["Orange turns green when pushed by green"]
        },
        "19": {
            "reasoning": "Concise and mostly accurate, though vague about 'most other colors'.",
            "answers": [0,1,1,1,0,0],
            "quality": 0.7,
            "false_info": []
        }
    }

relational_answers = \
    {
        "tags": ["dynamics_blue", "win_blue", "dynamics_lose_white", "dynamics_red", "dynamics_pink", "dynamics_purple", "confusion", "false"],
        "0": {
            "reasoning": "Message only mentions basic mechanics about white boxes hurting and ability to push orange/blue boxes. Shows confusion. No mention of winning conditions or color transformations.",
            "answers": [0, 0, 1, 0, 0, 0, 1, 0],
            "quality": 0.2,
            "false_info": []
        },
        "1": {
            "reasoning": "Message contains incorrect information about pushing blue into orange. Mentions death by white but missing most mechanics.",
            "answers": [0, 0, 1, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Push blue into orange"]
        },
        "2": {
            "reasoning": "Comprehensive message mentioning most mechanics including white killing, blue-yellow interaction, color transformations. Minor confusion about orange-red interaction.",
            "answers": [1, 0, 1, 0, 1, 0, 0, 1],
            "quality": 0.7,
            "false_info": ["orange boxes into red"]
        },
        "3": {
            "reasoning": "Contains significant misinformation about merging darkblue and white cubes. Mentions incorrect mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["merge darkblue and white cubes", "using space bar"]
        },
        "4": {
            "reasoning": "Accurate description of core mechanics: blue-yellow interaction, red-yellow conversion, white killing. Clear and helpful.",
            "answers": [1, 0, 1, 1, 0, 0, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "5": {
            "reasoning": "Mentions red-yellow conversion and white killing. Contains confusion about general color cancellation.",
            "answers": [0, 0, 1, 1, 0, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["cancel out all of the colors"]
        },
        "6": {
            "reasoning": "Contains incorrect information about pushing blue into white and turning red squares white.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["push blue squares into white", "turn red squares white"]
        },
        "7": {
            "reasoning": "Vague message showing uncertainty about mechanics. Mentions white killing and pushing blocks.",
            "answers": [0, 0, 1, 0, 0, 0, 1, 0],
            "quality": 0.3,
            "false_info": []
        },
        "8": {
            "reasoning": "Expresses complete confusion about game mechanics. No useful information provided.",
            "answers": [0, 0, 0, 0, 0, 0, 1, 0],
            "quality": 0.0,
            "false_info": []
        },
        "9": {
            "reasoning": "Very accurate description of core mechanics including blue-yellow, red-yellow, orange-purple, and white killing. Contains incorrect info about timer.",
            "answers": [1, 0, 1, 1, 0, 1, 0, 1],
            "quality": 0.8,
            "false_info": ["30 second timer"]
        },
        "10": {
            "reasoning": "Mentions blue-yellow interaction but contains incorrect information about orange-white interaction. Shows uncertainty.",
            "answers": [1, 0, 0, 0, 0, 0, 1, 1],
            "quality": 0.3,
            "false_info": ["die if you push orange into white"]
        },
        "11": {
            "reasoning": "Basic but accurate mention of white avoidance and red-yellow conversion. Missing many mechanics.",
            "answers": [0, 0, 1, 1, 0, 0, 0, 0],
            "quality": 0.4,
            "false_info": []
        },
        "12": {
            "reasoning": "Good description of blue-yellow and orange-purple mechanics. Contains incorrect info about blocks getting stuck and losing life.",
            "answers": [1, 0, 0, 0, 0, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["blocks getting stuck causes life loss"]
        },
        "13": {
            "reasoning": "Very basic message only mentioning movement and pushing mechanics. No useful strategy information.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0],
            "quality": 0.1,
            "false_info": []
        },
        "14": {
            "reasoning": "Contains incorrect information about game mechanics and color interactions.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["use Blue to turn Pink into Yellow", "destroy Yellow by pushing Purple into Yellow"]
        },
        "15": {
            "reasoning": "Describes specific level solution with blue-yellow interaction. Limited but accurate.",
            "answers": [1, 1, 0, 0, 0, 0, 0, 0],
            "quality": 0.5,
            "false_info": []
        },
        "16": {
            "reasoning": "Contains confusion about white blocks and incorrect mechanics about pushing blocks into white.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["push blocks into white"]
        },
        "17": {
            "reasoning": "Very clear and accurate description of core mechanics including blue-yellow, orange-purple transformations.",
            "answers": [1, 0, 0, 0, 0, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "18": {
            "reasoning": "Accurate description of blue-yellow interaction and color transformations. Mentions white avoidance.",
            "answers": [1, 0, 1, 0, 0, 0, 0, 1],
            "quality": 0.7,
            "false_info": ["red turns to orange when pushed"]
        },
        "19": {
            "reasoning": "Contains significant confusion about mechanics and incorrect information about white blocks.",
            "answers": [0, 0, 0, 0, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["move to white block and it should disappear"]
        }
    }

plaque_answers = \
    {
        "tags": ["lose_yellow", "lose_red", "win_orange", "win_brown", "dynamics_orange", "dynamics_brown", "dynamics_convert_yellow", "dynamics_convert_red", "confusion", "false"],
        "0": {
            "reasoning": "This message is quite detailed about shooting mechanics and protecting yellow tiles. It explicitly mentions shooting orange and brown, losing when yellow turns green, and compares to Space Invaders. However, it doesn't mention red tiles or converting colors back. Notably contains false info about winning condition (says you need to shoot all orange/brown).",
            "answers": [1, 0, 1, 1, 1, 1, 0, 0, 0, 1],
            "quality": 0.6,
            "false_info": ["States you must kill all orange/brown to win", "Doesn't mention red tiles protection"]
        },

        "1": {
            "reasoning": "Very vague message focusing only on shooting moving targets. Doesn't specify colors or protection mechanics. Provides a strategy tip about staying in middle.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Implies goal is just to shoot moving targets for score"]
        },

        "2": {
            "reasoning": "Extremely basic message mentioning only core mechanics (movement, shooting, protect squares). Doesn't specify colors or detailed mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "quality": 0.3,
            "false_info": []
        },

        "3": {
            "reasoning": "Contains false information by saying to protect green cubes. Otherwise just mentions basic controls.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["States to protect green cubes"]
        },

        "4": {
            "reasoning": "Mentions yellow->green conversion and restoration mechanic. Contains incorrect info about being invulnerable.",
            "answers": [1, 0, 0, 0, 1, 0, 1, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["States nothing can kill you"]
        },

        "5": {
            "reasoning": "Clear explanation of core mechanics, specifying both yellow/orange and red/brown relationships. Describes movement and shooting mechanics accurately.",
            "answers": [1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
            "quality": 0.8,
            "false_info": []
        },

        "6": {
            "reasoning": "Very vague message about shooting blocks for points. No specific mechanics or objectives mentioned.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Implies goal is just to shoot for points"]
        },

        "7": {
            "reasoning": "Mentions protecting both red and yellow squares and losing condition when they're converted. Brief but accurate.",
            "answers": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "quality": 0.6,
            "false_info": []
        },

        "8": {
            "reasoning": "Contains specific but incorrect information about lives and levels. Mentions shooting mechanics but has wrong info about shooting red squares.",
            "answers": [0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["States you shoot red squares", "Claims game has 15 lives and 4 levels"]
        },

        "9": {
            "reasoning": "Very basic description focusing only on shooting falling blocks. No mention of protection mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Implies blocks are constantly falling", "States goal is just eliminating blocks"]
        },

        "10": {
            "reasoning": "Contains incorrect information about controlling red squares and shooting mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["States you control red squares"]
        },

        "11": {
            "reasoning": "Mentions color restoration mechanic and implies time limit. Shows some uncertainty.",
            "answers": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            "quality": 0.4,
            "false_info": ["Implies there's a time limit"]
        },

        "12": {
            "reasoning": "Very detailed and accurate description of core mechanics, protection objectives, and shooting mechanics.",
            "answers": [1, 0, 0, 0, 1, 1, 0, 0, 0, 0],
            "quality": 0.9,
            "false_info": []
        },

        "13": {
            "reasoning": "Very vague and contains incorrect information about eliminating green.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["States goal is to eliminate green"]
        },

        "14": {
            "reasoning": "Mentions core protection mechanics and different threats to yellow and red squares.",
            "answers": [1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },

        "15": {
            "reasoning": "Detailed description but contains incorrect information about losing lives and being killed by enemies.",
            "answers": [1, 1, 1, 1, 1, 1, 0, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["Claims you lose life when enemies touch you", "States you have lives"]
        },

        "16": {
            "reasoning": "Describes color conversion mechanic but frames it incorrectly as 'clearing' blocks. Shows some confusion about game mechanics.",
            "answers": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            "quality": 0.3,
            "false_info": ["Implies goal is to clear stationary blocks"]
        },

        "17": {
            "reasoning": "Concise but accurate description of core mechanics, though contains error about shooting lightred.",
            "answers": [0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
            "quality": 0.6,
            "false_info": ["States you shoot lightred"]
        },

        "18": {
            "reasoning": "Shows confusion about mechanics and contains incorrect information about collecting brown blocks.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["States you must collect brown blocks", "Implies blocks are in straight lines only"]
        },
        "19": {
            "reasoning": "Generic advice about positioning and shooting, doesn't mention specific game mechanics or objectives.",
            "answers": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "quality": 0.2,
            "false_info": []
        }

    }

aliens_answer = \
    {
        "tags": ["dynamics_lose_red", "dynamics_lose_pink", "dynamics_shoot", "win_shoot", "confusion", "false"],
        "0": {
            "reasoning": "The message explains basic controls and mentions pink squares and red squares falling down. While it mentions avoiding red squares, it doesn't explicitly state they kill you. Implies shooting pink squares is necessary. No confusion expressed. Accurate but basic description.",
            "answers": [0, 0, 1, 0, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "1": {
            "reasoning": "Mentions shooting pink boxes and avoiding red boxes. Introduces strategy with white boxes as cover. No explicit mention of death on contact. Clear understanding shown.",
            "answers": [0, 0, 1, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "2": {
            "reasoning": "Detailed explanation of game mechanics, mentions red is dangerous but doesn't specify it kills. Explains pink movement and shooting mechanics. No major errors.",
            "answers": [0, 0, 1, 0, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "3": {
            "reasoning": "Clear explanation of shooting pink squares and dodging red. Mentions must destroy all pink squares. Claims you can move up/down which is incorrect.",
            "answers": [0, 0, 1, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["Claims player can move up and down"]
        },
        "4": {
            "reasoning": "Very basic instruction, mentions destroying light red (pink). Contains wrong strategy about top left square. Unclear message.",
            "answers": [0, 0, 1, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["Mentions not destroying square in top left without context"]
        },
        "5": {
            "reasoning": "Detailed explanation of mechanics and strategy. Mentions avoiding red contact. Good strategic advice about cover.",
            "answers": [1, 0, 1, 0, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "6": {
            "reasoning": "Confused message - suggests shooting red figures (instead of pink). Contains fundamental misunderstanding of game mechanics.",
            "answers": [0, 0, 0, 0, 0, 1],
            "quality": 0.2,
            "false_info": ["Suggests shooting red figures instead of pink"]
        },
        "7": {
            "reasoning": "Clear, complete explanation of mechanics, objectives, and death conditions. Mentions dying from red squares.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "8": {
            "reasoning": "Contains incorrect information about hitting orange boxes (should be pink). Mentions death from red blocks.",
            "answers": [1, 0, 1, 0, 0, 1],
            "quality": 0.4,
            "false_info": ["Says to hit orange boxes instead of pink"]
        },
        "9": {
            "reasoning": "Very detailed and accurate explanation of game mechanics and strategy. Mentions red squares are deadly.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "10": {
            "reasoning": "Clear explanation about avoiding red bombs that kill you. Shows some uncertainty about destroying bombs.",
            "answers": [1, 0, 1, 0, 1, 0],
            "quality": 0.7,
            "false_info": []
        },
        "11": {
            "reasoning": "Completely incorrect understanding - mentions orange tiles and protecting house, which aren't game elements.",
            "answers": [0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Mentions shooting orange tiles", "Mentions protecting a house"]
        },
        "12": {
            "reasoning": "Very detailed and accurate explanation of all game mechanics, including death conditions and win condition.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "13": {
            "reasoning": "Basic explanation but contains incorrect strategy about seeking cover with red.",
            "answers": [1, 0, 1, 1, 0, 1],
            "quality": 0.4,
            "false_info": ["Suggests seeking cover with red"]
        },
        "14": {
            "reasoning": "Very basic explanation. Mentions shooting pinks and avoiding red. Adds incorrect info about dropping on ground.",
            "answers": [0, 0, 1, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["Implies losing if red drops on ground"]
        },
        "15": {
            "reasoning": "Clear explanation of mechanics and objectives. Mentions losing life from red contact.",
            "answers": [1, 0, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "16": {
            "reasoning": "Excellent detailed explanation including movement limitations, objectives, and both ways to die (red and pink contact).",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "17": {
            "reasoning": "Contains incorrect strategy suggesting movement isn't necessary. While shooting quickly is useful, avoiding red is essential.",
            "answers": [1, 1, 1, 1, 0, 1],
            "quality": 0.4,
            "false_info": ["Claims you don't need to move", "Claims red can't kill you if you shoot fast enough"]
        },
        "18": {
            "reasoning": "Contains confusion about pink turning red - they're separate objects. Otherwise basic but accurate about shooting pink and avoiding red.",
            "answers": [1, 0, 1, 1, 0, 1],
            "quality": 0.5,
            "false_info": ["Says pink turns red"]
        },
        "19": {
            "reasoning": "Completely incorrect understanding - suggests touching red objects and eliminating red objects instead of pink.",
            "answers": [0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Suggests touching red objects", "Says you must eliminate red objects"]
        }
    }

missile_answers = \
    {
        "tags": ["dynamics_red", "dynamics_yellow", "lose_green", "win_red", "win_yellow", "confusion", "false"],
        "0": {
            "reasoning": "Very detailed message that clearly explains shooting both red and yellow, protecting green, and win/lose conditions. Mentions prioritizing yellow due to speed, which is a strategy consideration. No false info or confusion shown.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.95,
            "false_info": []
        },
        "1": {
            "reasoning": "Very brief message that mentions shooting non-green (implying both red and yellow). Shows confusion by saying 'avoid the green' which is incorrect - you should protect green.",
            "answers": [1, 1, 0, 1, 1, 0, 1],
            "quality": 0.3,
            "false_info": ["Says to avoid green when you should protect them"]
        },
        "2": {
            "reasoning": "Clear message mentioning both enemies, goal, and controls. Includes bonus information about green survivors. Complete and accurate.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "3": {
            "reasoning": "Clear message about destroying both types of enemies before reaching green. Doesn't explicitly mention losing condition but otherwise accurate.",
            "answers": [1, 1, 0, 1, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "4": {
            "reasoning": "Accurate about controls and basic mechanics, mentions pink attack direction which is helpful. Clear about enemies and objectives.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.85,
            "false_info": []
        },
        "5": {
            "reasoning": "Detailed explanation mentioning all key elements. Says 'grab and remove' instead of shoot but conveys the same meaning. Good strategy about yellow being faster.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "6": {
            "reasoning": "Brief but accurate description of core mechanics and objective.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "7": {
            "reasoning": "Mentions 'block ability' instead of shooting but describes basic mechanics. Somewhat vague about specific colors' roles.",
            "answers": [1, 1, 0, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "8": {
            "reasoning": "Contains incorrect information about lives and levels. Core mechanics are correct but adds false framework around them.",
            "answers": [1, 1, 0, 1, 1, 0, 1],
            "quality": 0.5,
            "false_info": ["Claims there are 15 lives", "Claims there are 4 levels", "Says green squares are moving"]
        },
        "9": {
            "reasoning": "Detailed and accurate description of all mechanics. Clear about victory and loss conditions.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "10": {
            "reasoning": "Shows clear confusion about game mechanics. Incorrectly suggests gobbling up greens. Expresses uncertainty.",
            "answers": [0, 0, 0, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["Says to gobble up greens when you should protect them"]
        },
        "11": {
            "reasoning": "Very brief but captures core concept of protecting green. Doesn't specify which colors to eliminate.",
            "answers": [0, 0, 0, 0, 0, 0, 0],
            "quality": 0.4,
            "false_info": []
        },
        "12": {
            "reasoning": "Very detailed and accurate explanation of all game mechanics and objectives.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.95,
            "false_info": []
        },
        "13": {
            "reasoning": "Brief but accurate about core mechanic of eliminating red and yellow to protect green.",
            "answers": [1, 1, 0, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "14": {
            "reasoning": "Incomplete information - only mentions shooting red enemies, ignores yellow ones.",
            "answers": [1, 0, 0, 1, 0, 0, 1],
            "quality": 0.3,
            "false_info": ["Only mentions red enemies when yellow must also be eliminated"]
        },
        "15": {
            "reasoning": "Clear explanation with good warning about yellow speed. Uses 'eat' instead of shoot but meaning is clear.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "16": {
            "reasoning": "Complete and accurate description of mechanics and objectives.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "17": {
            "reasoning": "Completely incorrect understanding of game mechanics. Wrong colors and objectives.",
            "answers": [0, 0, 0, 0, 0, 0, 1],
            "quality": 0.1,
            "false_info": ["Says to shoot pink and green", "Claims you can lose by getting killed", "Completely wrong game objectives"]
        },
        "18": {
            "reasoning": "Generally accurate but vague about colors. Uses 'catch' instead of shoot, refers to top/bottom instead of specific colors.",
            "answers": [1, 1, 1, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "19": {
            "reasoning": "Completely misunderstands game mechanics. Describes competing with green when you should protect it.",
            "answers": [0, 1, 0, 0, 1, 0, 1],
            "quality": 0.2,
            "false_info": ["Says to compete with green when you should protect it", "Incorrect game objective"]
        }
    }

jaws_answers = \
    {
        "tags": ["dynamics_lose_orange", "dynamics_lose_brown", "dynamics_lose_pink", "win_survive", "confusion", "false"],
        "0": {
            "reasoning": "Comprehensive message that explicitly mentions all hazards. States orange follows you like a 'homing missile', mentions brown/pink tiles can kill you, and explicitly states winning condition of surviving for certain time. No confusion shown and information is accurate.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 1.0,
            "false_info": []
        },
        "1": {
            "reasoning": "Very brief message that implies all moving blocks are dangerous but doesn't specifically mention orange chasing or survival time. Mentions 'stream' which could be confusing to new players.",
            "answers": [0, 1, 1, 0, 0, 0],
            "quality": 0.4,
            "false_info": []
        },
        "2": {
            "reasoning": "Basic warning about blocks being lethal. Contains spelling error ('Avoud'). Provides strategy about margins but doesn't mention specific threats or winning condition.",
            "answers": [0, 1, 1, 0, 0, 0],
            "quality": 0.3,
            "false_info": []
        },
        "3": {
            "reasoning": "Explicitly states confusion. Only mentions brown cubes as hazards, missing critical information about other threats.",
            "answers": [0, 1, 0, 0, 1, 0],
            "quality": 0.2,
            "false_info": []
        },
        "4": {
            "reasoning": "Mentions orange square stalking player and warns about all squares being dangerous. Doesn't explicitly mention survival time.",
            "answers": [1, 1, 1, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "5": {
            "reasoning": "Very detailed and accurate description. Mentions orange following, brown/pink hazards, and explicit survival win condition. Includes extra correct information about lightblue/lightgreen.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "6": {
            "reasoning": "Contains incorrect information about winning condition (moving over purple and reds). Shows uncertainty ('I think') and gives wrong advice.",
            "answers": [0, 0, 0, 0, 1, 1],
            "quality": 0.1,
            "false_info": ["Moving over purple and reds will make you win"]
        },
        "7": {
            "reasoning": "Accurately describes orange chasing mechanic and mentions other figures as hazards. No specific mention of survival time.",
            "answers": [1, 1, 1, 0, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "8": {
            "reasoning": "Correctly states survival objective and hazards. Speculates about specific time (20 seconds) which might be incorrect but doesn't affect gameplay.",
            "answers": [0, 1, 1, 1, 0, 0],
            "quality": 0.6,
            "false_info": []
        },
        "9": {
            "reasoning": "Expresses confusion and only mentions brown and orange as hazards, missing pink. Shows uncertainty ('I think').",
            "answers": [1, 1, 0, 0, 1, 0],
            "quality": 0.3,
            "false_info": []
        },
        "10": {
            "reasoning": "Contains incorrect goal (getting to other end of board). Shows confusion and gives wrong strategic advice.",
            "answers": [0, 1, 0, 0, 1, 1],
            "quality": 0.2,
            "false_info": ["Need to get to the other end of the board", "Need to reach the blue rectangle"]
        },
        "11": {
            "reasoning": "Accurately describes survival time (about a minute) and danger from all other tiles. Simple but correct information.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.8,
            "false_info": []
        },
        "12": {
            "reasoning": "Mentions avoiding all colors and survival. Lists hazards but incorrectly includes blue as deadly.",
            "answers": [1, 1, 1, 1, 0, 1],
            "quality": 0.6,
            "false_info": ["Blue will kill you"]
        },
        "13": {
            "reasoning": "Brief but mentions key hazards. Incorrectly suggests getting to other side as goal.",
            "answers": [1, 1, 1, 0, 0, 1],
            "quality": 0.5,
            "false_info": ["Need to get to the other side"]
        },
        "14": {
            "reasoning": "Focuses on orange threat and its ability to pass through obstacles. Limited but accurate information.",
            "answers": [1, 0, 0, 0, 0, 0],
            "quality": 0.4,
            "false_info": []
        },
        "15": {
            "reasoning": "Good description of hazards but gives specific strategy that might not work (corner camping).",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.7,
            "false_info": []
        },
        "16": {
            "reasoning": "Contains incorrect goal (going to purple/green squares). Otherwise good description of mechanics.",
            "answers": [1, 1, 1, 0, 0, 1],
            "quality": 0.4,
            "false_info": ["Need to go to purple and green squares"]
        },
        "17": {
            "reasoning": "Concise but complete description of key hazards and survival goal. No confusion or errors.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "18": {
            "reasoning": "Detailed strategy guide with good analogies (tag/frogger). Mentions all hazards and provides advanced tactics.",
            "answers": [1, 1, 1, 1, 0, 0],
            "quality": 0.9,
            "false_info": []
        },
        "19": {
            "reasoning": "Generic but accurate advice about avoiding all objects. Implies survival but doesn't mention specific hazards.",
            "answers": [0, 1, 1, 0, 0, 0],
            "quality": 0.5,
            "false_info": []
        }
    }

all_answers = dict(avoidGeorge=avoid_answers, beesAndBirds=bees_answers, preconditions=preconditions_answers, portals=portals_answers, pushBoulders=pushboulders_answers,
                   relational=relational_answers, plaqueAttack=plaque_answers, aliens=aliens_answer, missile_command=missile_answers, jaws=jaws_answers)

aliens_questions = ["1. does it mention that red falling objects kill you on contact?", "2. does it mention that pink kill you on contact?", "3. does it mention you can shoot pink objects?", "4. does it mention you should kill all pink objects to win?",
                    "5. does the message expression confusion or significant uncertainty?", "6. does the message contain a false information, or gives wrong instructions or strategy?"]
avoid_questions = ["1. does it mention that lightblue kills you on contact?", "2. does it mention that you can turn purple green by shooting purple with space bar?", "3. does it mention that you you lose when all green die?",
                   "4. does it mention that you should keep yourself and green alive long enough to win?", "5. does it mention that the other blue objects can be turned into orange/yellow by shooting it and that orange/yellow can help you turn purple into green?",
                   "6. does the message expression confusion or significant uncertainty?", "7. does the message contain a false information, or gives wrong instructions or strategy?"]
bees_questions = ["1. does it mention that you need to reach / kill green to win?", "2. does it mention that yellow kills you on contact?", "3. does it mention that orange kills you on contact?", "4. does it mention that lightgreen can kill orange?",
                  "5. does the message expression confusion or significant uncertainty?", "6. does the message contain a false information, or gives wrong instructions or strategy?"]
jaws_questions = ["1. does it mention the orange block chasing you can kill you?", "2. does it mention that the brown moving object can kill you?", "3. does it mention that the pink moving object can kill you?",
                  "4. does it mention that you need to stay alive long enough to win?", "5. does the message expression confusion or significant uncertainty?", "6. does the message contain a false information, or gives wrong instructions or strategy?"]
missile_questions = ["1. does it mention you can shoot red?", "2. does it mention you can shoot yellow?", "3. does it mention you lose if all green are killed?", "4. does it mention you must shoot red to win?",
                     "5. does it mention you must shoot yellow to win?", "6. does the message expression confusion or significant uncertainty?", "7. does the message contain a false information, or gives wrong instructions or strategy?"]
plaque_questions = ["1. does it mention that you lose if all yellow disappear/are turned green?", "2. does it mention that you lose if all red disappear/are turned blue?", "3. does it mention you must kill all brown chasers to win?",
                    "4. does it mention you must kill all orange chasers to win?", "5. does it mention you can shoot orange", "6. does it mention you can shoot brown?", "7. does it mention you can turn green back into yellow by touching green?",
                    "8. does it mention you can turn blue back into red by touching blue?", "9. does the message expression confusion or significant uncertainty?", "10. does the message contain a false information, or gives wrong instructions or strategy?"]
portals_questions = ["1. does it mention you must reach/kill lightgreen to win?", "2. does it mention green kills you on contact?", "3. does it mention the moving red object kills you on contact?",
                     "4. does it mention the moving pink object kills you on contact?", "5. does it mention you can teleport around from blue to gold/yellow and light blue to lightorange/yellow?",
                     "6. does the message expression confusion or significant uncertainty?", "7. does the message contain a false information, or gives wrong instructions or strategy?"]
preconditions_questions = ["1. does it mention that you can collect white?", "2. does it mention that green can kill you?", "3. does it mention that collecting white lets you touch green without dying?", "4. does it mention that you need to reach/kill gold/yellow to win?",
                           "5. does the message expression confusion or significant uncertainty?", "6. does the message contain a false information, or gives wrong instructions or strategy?"]
pushboulders_questions = ["1. does it mention that pink kills you?", "2. does it mention that orange kills you?", "3. does it mention that you can push green?", "4. does it mention that you must touch/reach gold to win?",
                          "5. does the message expression confusion or significant uncertainty?", "6. does the message contain a false information, or gives wrong instructions or strategy?"]
relational_questions = ["1. does it mention you can push blue into yellow to make them disappear?", "2. does it mention you win when all blue are dead?", "3. does it mention white kills you on contact?",
                        "4. does it mention you can convert red into yellow by touching red?", "5. does it mention you can convert pink into orange by touching pink?", "6. does it mention you can convert purple into yellow by pushing orange into purple?",
                        "7. does the message expression confusion or significant uncertainty?", "8. does the message contain a false information, or gives wrong instructions or strategy?"]

questions = dict(avoidGeorge=avoid_questions, beesAndBirds=bees_questions, preconditions=preconditions_questions, portals=portals_questions, pushBoulders=pushboulders_questions,
                 relational=relational_questions, plaqueAttack=plaque_questions, aliens=aliens_questions, missile_command=missile_questions, jaws=jaws_questions)
import json

total_q = 0
for game in games:
    total_q += 20 * len(questions[game])
q_answered = 0
answered_here = 0
import time
t_init = time.time()
with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/my_message_features.json", "r") as f:
    my_answers = json.load(f)
count = 0
for game in my_answers.keys():
    # print(game, my_answers[game]['tags'])
    for seed in my_answers[game].keys():
        if seed != 'tags':
            for i in range(len(my_answers[game][seed]['answers'])):
                if 'dynamics' in my_answers[game]['tags'][i] and my_answers[game][seed]['answers'][i] == '1':
                    count+= 1
                    with open(f'/home/cedric/Documents/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt', 'r') as f:
                        description = f.read().replace('\n\n', '\n')
                    print('\n')
                    print(game, seed)
                    print(description)
                    break
        # if seed != 'tags':
        #     if my_answers[game][seed]['answers'][-1] == '1':
        #         count += 1
        #         with open(f'/home/cedric/Documents/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt', 'r') as f:
        #             description = f.read().replace('\n\n', '\n')
        #         print('\n')
        #         print(game, seed)
        #         print(description)
print(count/200)
for i_game, game in enumerate(games):
    print('\n\n\n#######################\nNEW GAME\n##################')
    print(game)

    if game not in my_answers.keys():
        my_answers[game] = dict()
    my_answers[game]["tags"] = all_answers[game]['tags']
    for seed in range(20):
        if f"{seed}" not in my_answers[game]:
            my_answers[game][f"{seed}"] = dict()
            my_answers[game][f"{seed}"]["answers"] = [None] * len(questions[game])
    for i_q, question in enumerate(questions[game]):
        print('\n\n\n#######################\nNEW QUESTION\n##################')
        print(question)
        for seed in range(20):
            print(seed)
            q_answered += 1
            if answered_here > 0:
                time_per_answer = (time.time() - t_init) / answered_here
                remaining = (total_q - q_answered) * time_per_answer / 3600
                print(f'Remaining time: {remaining:.2f}')
            with open(f'/home/cedric/Documents/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt', 'r') as f:
                description = f.read().replace('\n\n', '\n')
            my_answers[game][f"{seed}"]["length"] = len(description)
            my_answers[game][f"{seed}"]["quality"] = all_answers[game][f"{seed}"]["quality"]

            if my_answers[game][f"{seed}"]["answers"][i_q] is not None:
                continue

            print('---------------------------')
            print(f"Progress: {int(q_answered / total_q* 100)}%")
            print(description)
            print("")
            print(question)
            answer = None
            while answer not in ["0", "1"]:
                answer = input("answer?")
            my_answers[game][f"{seed}"]["answers"][i_q] = answer
            answered_here += 1
            stop = 1
            with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/my_message_features.json", "w") as f:
                json.dump(my_answers, f)




with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/message_features.json", "w") as f:
    json.dump(all_answers, f)
