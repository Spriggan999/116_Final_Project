"""enc/lib/taxonomy.py (owner: encdata) -- the unified semantic taxonomy and the per-source name -> class rules.
Shards store RAW source class ids + their names; the mapping below is applied at load time, so it can be refined without
re-rendering. Documented in enc/FORMAT.md (class list) and enc/data/TAXONOMY.md (generated table with counts)."""
import re
import numpy as np

CLASSES = ['floor', 'wall', 'ceiling', 'ground', 'sky', 'trunk', 'foliage', 'rock', 'rack_shelf', 'box_pallet', 'seat',
           'table_cabinet', 'door_window', 'structure', 'vehicle', 'person_animal', 'lamp', 'appliance', 'small_object',
           'water', 'other']
NUM_CLASSES = len(CLASSES)          # 21
IGNORE = 255                        # unlabelled / unknown: never a target
SKY = CLASSES.index('sky')          # 4
STAGE = 254                         # internal marker: "architecture, class unknown" -> resolved geometrically (floor/wall/ceiling)
C = {n: i for i, n in enumerate(CLASSES)}

# ordered keyword rules: the first rule with a matching keyword wins. Keywords match as substrings of the lower-case name.
RULES = [
    ('sky', ['sky', 'backdrop']),
    ('floor', ['floor', 'floorc', 'carpet', 'doormat', 'yard', 'platform', 'balcony']),
    ('ceiling', ['ceiling', 'roofdeck', 'roof', 'skylight']),
    ('wall', ['wall', 'clad', 'block', 'partition', 'skirting', 'whitepaint', 'greenpaint', 'darkpaint', 'panel', 'board', 'cubby']),
    ('rock', ['rock', 'boulder', 'stone', 'sta', 'cliff']),
    ('ground', ['ground', 'terrain', 'road', 'dirt', 'soil', 'sand', 'path', 'moss', 'blade']),
    ('rack_shelf', ['rack', 'rackup', 'rackbm', 'shelf', 'shelfc', 'shelves', 'locker']),
    ('box_pallet', ['box', 'pallet', 'crate', 'wrap', 'barrel', 'container', 'tote', 'jerrycan', 'can', 'bin', 'basket',
                    'case', 'chest', 'drum', 'bucket', 'tank', 'gift', 'casket', 'safe', 'breadbin', 'soapbox']),
    ('vehicle', ['forklift', 'forkbody', 'slift', 'jack', 'car', 'truck', 'vehicle', 'bicycle', 'motorcycle', 'tyre', 'cart',
                 'wheelbarrow', 'skateboard', 'bike']),
    ('person_animal', ['person', 'animal', 'cat', 'dog', 'human']),
    ('trunk', ['bark', 'trunk', 'stump', 'root', 'roots', 'branch', 'branches', 'log', 'wood', 'firewood']),
    ('foliage', ['leaves', 'leaf', 'foliage', 'bush', 'fern', 'hedge', 'tree', 'grass', 'vegetation', 'flowerbed']),
    ('seat', ['chair', 'chairs', 'armchairs', 'sofa', 'couch', 'bed', 'bedframe', 'bench', 'stool', 'seat', 'chaise', 'hammock', 'crib', 'sitting',
              'swing', 'sunbed']),
    ('table_cabinet', ['table', 'desk', 'cabinet', 'dresser', 'counter', 'wardrobe', 'nightstand', 'credenza', 'drawer', 'vanity',
                       'island', 'workstation', 'console', 'storage', 'bar', 'piano', 'tablecloth']),
    ('door_window', ['door', 'window', 'curtain', 'blinds', 'gate', 'glass', 'mirror', 'shade', 'shutter']),
    ('lamp', ['lamp', 'light', 'lights', 'chandelier', 'candle', 'lampglow']),
    ('appliance', ['appliance', 'fridge', 'freezer', 'oven', 'stove', 'stovetop', 'cooker', 'microwave', 'washer', 'washing', 'dishwasher',
                   'tv', 'monitor', 'computer', 'laptop', 'printer', 'speaker', 'heater', 'radiator', 'boiler', 'furnace',
                   'conditioner', 'generator', 'machine', 'fan', 'toilet', 'sink', 'bathtub', 'shower', 'showerhead', 'urinal',
                   'bidet', 'basin', 'washbasin', 'jacuzzi', 'fireplace', 'treadmill', 'projector', 'hood', 'vent', 'mixer', 'toaster',
                   'kettle', 'dryer', 'equipment', 'game', 'player', 'radio', 'tap']),
    ('structure', ['pillar', 'beam', 'stair', 'stairs', 'staircase', 'step', 'rail', 'railing', 'fence', 'fencing', 'truss', 'steel', 'steeldark', 'galv', 'pipe',
                   'duct', 'sprinkler', 'safety', 'yellow', 'ladder', 'post', 'lattice', 'chimney', 'bridge', 'shack', 'house', 'tent',
                   'awning', 'building', 'signs', 'aislesigns', 'labels', 'alarm', 'extinguisher', 'outside', 'bower', 'playground', 'slide', 'stall']),
    ('water', ['water', 'pool', 'fountain', 'aquarium', 'river', 'lake']),
]
_FIX = {'balcony_railing': 'structure', 'ironing_board': 'small_object', 'wall_desk': 'table_cabinet', 'panel_screen': 'small_object',
        'stuffed_animal': 'small_object', 'toilet_brush_holder': 'small_object', 'firewood_holder': 'small_object',
        'fireplace_utensil': 'small_object', 'desk_clutter': 'small_object', 'object__outside': 'small_object',
        'ceiling_fan': 'lamp', 'floor__outside': 'ground', 'pool_table': 'table_cabinet', 'ping_pong_table': 'table_cabinet',
        'water_dispenser': 'appliance', 'watering_can': 'small_object', 'christmas_tree': 'small_object',
        'carpet_roll': 'small_object', 'toilet_paper': 'small_object', 'toilet_brush': 'small_object', 'toilet_cleaner': 'small_object',
        'paper_towel_dispenser': 'small_object', 'hand_truck:hand_truck': 'vehicle', 'tool_cart:tool_cart': 'vehicle',
        'industrial_storage_cart:industrial_storage_cart': 'vehicle', 'power_box_01:power_box_': 'appliance', 'utility_box_01:utility_box_': 'appliance',
        'dog_bed': 'small_object', 'cake_stand': 'small_object', 'box_of_tissue': 'small_object', 'tissue_box': 'small_object',
        'jewelry_box': 'small_object', 'box_of_fruit': 'small_object', 'storage_box': 'box_pallet', 'fire_dish': 'small_object',
        'fire_pit': 'structure', 'wooden_ladder:wooden_ladder': 'structure', 'wooden_house': 'structure', 'rocking_horse': 'small_object',
        'bathroom_shelf': 'rack_shelf', 'kitchen_shelf': 'rack_shelf', 'trash_can': 'box_pallet', 'lamp_table': 'table_cabinet',
        'bed_table': 'table_cabinet', 'bar_cabinet': 'table_cabinet', 'tv_stand': 'table_cabinet', 'light_switch': 'small_object',
        'glass': 'small_object', 'window_frame': 'door_window', 'shower_wall': 'wall', 'kitchen_wall': 'wall', 'fireplace_wall': 'wall',
        'toilet_stall': 'structure', 'floor_mat': 'floor', 'shower_mat': 'floor', 'tile': 'small_object'}


# ---- public datasets -------------------------------------------------------------------------------------------------
MIDAIR = {'sky': 'sky', 'animals': 'person_animal', 'trees': 'foliage', 'dirt ground': 'ground', 'ground vegetation': 'ground',
          'rocky ground': 'ground', 'boulders': 'rock', 'empty': None, 'water plane': 'water', 'man-made construction': 'structure',
          'road': 'ground', 'train track': 'structure', 'road sign': 'structure', 'other man-made objects': 'other'}
# TartanAir v2 names are concatenated words ('bakerycounterdoor'): ordered SUBSTRING rules, first hit wins ('=' prefix: exact name).
# 'building' is the whole shell of an environment (floor + walls + ceiling in one class) -> STAGE (resolved by the surface normal).
TA_RULES = [
    (None, ['=z', '=cameraactor', '=staticmeshactor', '=lightrayshape', '=leafdecal']),
    ('STAGE', ['=building']),
    ('sky', ['sky']),
    ('structure', ['=ventpipeclamp', '=toiletstall', '=portablerestroom']),
    ('small_object', ['computermouse', 'bathproduct', 'poster', 'medicalclamp', 'tabletpc', 'toiletpaper', 'toiletbrush', 'toiletcleaner', 'toiletlid', 'lightswitch', 'lightbulbstring', 'floorstand', 'planter', 'flowerpot',
                      'watermelon', 'watercontainer', 'doormat', 'cardboardbox', 'tissuebox', 'decorativecookiebox', 'emptysausagebox', 'pencilcase',
                      'firealarm', 'fireextinguisher', 'paperstand', 'papertray', 'knifestand', 'roundstand', 'dripstand', 'bedsheet', 'woodenblock',
                      'shoppingbags', 'trashbag', 'railgatebase', 'tvremote', 'boxedfood', 'boxedlaundry', 'frozenfoodboxed', 'petfoodboxed', 'teaboxed',
                      'eggcarton', 'brothcarton', 'milkcarton', 'chipscylinder', 'guitarmount', 'photoframe', 'pictureframe', 'mousepad']),
    ('vehicle', ['=car', '=train', 'trainflat', 'semitrailer', 'cargocar', 'coalcar', 'bogie', 'shoppingcart', 'cleaningcart', 'handtruck', 'wheelchair',
                 'landrig', 'chasis', 'tireassembly', 'stretcher', 'forklift']),
    ('appliance', ['refrigerat', 'floorradiator', 'radiator', 'bathtub', 'bathroomsink', 'washingsink', 'monitor', '=tv', 'computer', 'laptop', 'printer',
                   'copier', 'microwave', 'toaster', 'machine', 'sink', 'toilet', 'urinal', 'airconditi', 'cashregister', 'pointofsale', 'generator',
                   'tomograph', 'robotarm', 'cooker', 'watercooler', 'handdryer', 'fireplace', 'compressor', 'defibrillator', 'negatoscope', '=fan',
                   'electricalcompensator', 'electricalshield', 'electricalbox', 'electricmeter', 'atm', 'elevator']),
    ('lamp', ['light', 'lamp', 'lantern', 'reflector']),
    ('structure', ['scaffold', 'pipe', 'beam', 'pillar', 'column', 'support', 'ladder', 'stair', 'handrail', 'railing', 'rail', 'fence', 'pole', 'post',
                   'conduit', 'cable', 'wire', 'truss', 'crane', 'ramp', 'vent', 'duct', 'sign', 'bollard', 'silo', 'smokestack', 'track', 'partition',
                   'obstacle', 'barricade', 'concreteblock', 'bumper', 'balcony', 'doorway', 'brace', 'tower', 'railroad', 'stall', 'screendivider', 'tarp']),
    ('door_window', ['door', 'window', 'blinds', 'curtain', 'gate', 'mirror']),
    ('ceiling', ['ceiling', 'cieling', 'roof']),
    ('floor', ['floor', 'carpet', 'wooddeck', 'sidewalk', 'platform']),
    ('wall', ['wall', 'metalpanel', 'kitchenborder']),
    ('trunk', ['treetrunk', 'stump', 'root', 'lumber']),
    ('foliage', ['foliage', 'tree', 'bush', 'hedge', 'plant', 'vine', 'flower', 'weed', 'grass']),
    ('rock', ['rock']),
    ('ground', ['ground', 'road', 'curb']),
    ('rack_shelf', ['shelf', 'rack', 'refrigeratedcase']),
    ('box_pallet', ['pallet', 'box', 'crate', 'carton', 'container', 'barrel', 'drum', 'spool', 'tank', 'cylinder', 'dumpster', 'trashcan', 'garbagecan',
                    'canister', 'storagetub', 'basket', 'debris', 'plywood', 'brick', 'safe']),
    ('seat', ['chair', 'sofa', 'couch', 'bench', 'beanbag', 'babybed', 'loftbed', '=bed']),
    ('table_cabinet', ['table', 'desk', 'cabinet', 'cupboard', 'dresser', 'counter', 'nightstand', 'drawer', 'tvstand', 'stand']),
]


def map_ta(name, source):
    n = name.lower().strip()
    for cls, keys in TA_RULES:
        for k in keys:
            if (k[0] == '=' and n == k[1:]) or (k[0] != '=' and k in n):
                return IGNORE if cls is None else STAGE if cls == 'STAGE' else C[cls]
    return C['other'] if source.startswith('ta_fo') else C['small_object']


def map_name(name, source=''):
    """source class name -> unified class index (0..20), IGNORE (255), or STAGE (254: resolve by geometry).
    Names are split into tokens ([a-z]+ runs); a rule matches when one of its keywords equals a token. For our generated GLB
    scenes (material names like 'rackup', 'tree_t1_summer:leaves') the part after ':' is tried first."""
    n = (name or '').lower().strip()
    if n in ('', 'unnamed', 'void', 'unlabeled', 'unlabelled') or n.startswith('nomesh'):
        return IGNORE
    if source.startswith('midair'):
        return C[MIDAIR[n]] if MIDAIR.get(n) else IGNORE
    if source.startswith('ta_'):
        return map_ta(n, source)
    if n == 'unknown':                      # hssd-hab: the house shell (walls / floor / ceiling) has no class
        return STAGE
    if n in _FIX:
        return C[_FIX[n]]
    parts = [n.split(':')[-1], n] if ':' in n else [n]
    for part in parts:
        if part in ('body', ''):
            continue
        tokens = set(re.findall(r'[a-z]+', part))
        for cls, keys in RULES:
            if tokens & set(keys):
                return C[cls]
    return C['small_object'] if (source.startswith('hssd') or source.startswith('procthor')) else C['other']


def make_lut(sem_names, source=''):
    """{raw id (int or str): name} -> uint8 LUT of 65536 entries (65535 = no hit -> IGNORE)."""
    lut = np.full(65536, IGNORE, np.uint8)
    for k, name in sem_names.items():
        if int(k) < 65535:
            lut[int(k)] = map_name(name, source)
    return lut


def resolve_stage(sem, normals_cam, normals_valid, gravity_cam):
    """STAGE pixels (architecture without a class) -> floor / ceiling / wall from the normal against gravity:
    normal within 30 deg of up -> floor, of down -> ceiling, within 30 deg of horizontal -> wall, otherwise IGNORE."""
    m = sem == STAGE
    if not m.any():
        return sem
    up = -(normals_cam @ np.asarray(gravity_cam, np.float32))      # cos(angle to world-up)
    out = sem.copy()
    out[m] = IGNORE
    ok = m & normals_valid
    out[ok & (up > 0.866)] = C['floor']
    out[ok & (up < -0.866)] = C['ceiling']
    out[ok & (np.abs(up) < 0.5)] = C['wall']
    return out
