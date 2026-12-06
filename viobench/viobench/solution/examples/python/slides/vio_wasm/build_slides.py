"""Build editable slides with Python's standard library; convert using LibreOffice.

Run from this directory: python3 build_slides.py
"""
from pathlib import Path
from html import escape as esc
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAVY, INK, MUTED = '#122D42', '#17384B', '#526B7A'
PAPER, WHITE, TEAL, ORANGE = '#F3F6F7', '#FFFFFF', '#007F79', '#C45D32'
styles, pages, outline = [], [], []


def style(kind, attrs):
    name = f's{len(styles)}'
    styles.append(f'<style:style style:name="{name}" style:family="{kind}">{attrs}</style:style>')
    return name


def rect(x, y, w, h, fill, stroke=None):
    s = style('graphic', f'<style:graphic-properties draw:fill="solid" draw:fill-color="{fill}" draw:stroke="{ "solid" if stroke else "none"}" svg:stroke-color="{stroke or fill}"/>')
    return f'<draw:rect draw:style-name="{s}" svg:x="{x}in" svg:y="{y}in" svg:width="{w}in" svg:height="{h}in"/>'


def text(x, y, w, h, value, size=20, color=INK, bold=False, font='Lato'):
    s = style('paragraph', f'<style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.06in" fo:line-height="112%"/><style:text-properties fo:font-family="{font}" fo:font-size="{size}pt" fo:color="{color}" fo:font-weight="{"bold" if bold else "normal"}"/>')
    g = style('graphic', '<style:graphic-properties draw:fill="none" draw:stroke="none" fo:padding="0in" draw:auto-grow-height="false"/>')
    ps = ''.join(f'<text:p text:style-name="{s}">{esc(line)}</text:p>' for line in value.split('\n'))
    return f'<draw:frame draw:style-name="{g}" svg:x="{x}in" svg:y="{y}in" svg:width="{w}in" svg:height="{h}in"><draw:text-box>{ps}</draw:text-box></draw:frame>'


def slide(title, kicker, source, notes):
    i = len(pages) + 1
    body = rect(0, 0, 13.333, 7.5, PAPER)
    body += rect(0, 0, 0.16, 7.5, TEAL)
    body += text(.55, .30, 12, .3, kicker.upper(), 11, TEAL, True)
    body += text(.55, .84, 12.15, .8, title, 31, NAVY, True)
    body += rect(.55, 6.95, 12.2, .015, '#CFDADD')
    body += text(.55, 7.09, 11.75, .23, source, 8.5, MUTED)
    body += text(12.35, 7.05, .55, .3, f'{i:02d}', 12, TEAL, True)
    pages.append([body, notes])
    outline.append(f'## {i}. {title}\n\n{notes}\n\nSource: {source}\n')


def add(s):
    pages[-1][0] += s


def card(x, y, w, h, label, content, accent=TEAL, size=20):
    add(rect(x, y, w, h, WHITE))
    add(rect(x, y, .055, h, accent))
    add(text(x+.20, y+.18, w-.4, .5, label, 18, accent, True))
    add(text(x+.20, y+.86, w-.4, h-.98, content, size))


def banner(value, y=6.15, color=NAVY):
    add(rect(.55, y, 12.2, .57, color))
    add(text(.75, y+.12, 11.8, .4, value, 17, WHITE, True))


slide('Two ways to improve visual-inertial odometry', 'EECS 116 / viobench / 16 November 2026',
      'Local WASM artifacts + related C++ implementations; build provenance discussed on slide 12.',
      'The two requested artifacts are translation_scale_normal_new.wasm and ultra_uf2.wasm. '
      'This talk explains their apparent implementation families: a learned translation-scale hybrid '
      'and a deterministic ultra compute schedule. Binary sizes, hashes, exports and SIMD support '
      'are directly inspected. Algorithm settings come from related local source; a build manifest '
      'linking these exact filenames to compile flags was not found. Do not interpret normal_new '
      'or uf2 as documented version identifiers.')
card(.55, 2.05, 6, 3.45, 'LEARN THE DISPLACEMENT CORRECTION',
     'translation_scale_normal_new.wasm\n\nA tiny neural network adjusts how far\nthe estimator thinks the camera moved.', size=20)
card(6.75, 2.05, 6, 3.45, 'SPREAD THE COMPUTATION',
     'ultra_uf2.wasm\n\nA lighter visual budget and staged updates\nreduce work concentrated in one frame.', ORANGE, 20)
banner('Shared foundation: camera images + IMU → estimated camera motion')

slide('Both modules implement the same sensor-to-pose contract', '01 / Runtime interface',
      'solution/runtime/native/viobench_abi.h; both binaries’ export sections; related write_state() functions.',
      'WASM is the deployment format, rather than the estimation algorithm. The host initializes '
      'a reactor, supplies configuration, allocates buffers, and calls step for each frame. Each IMU '
      'row holds timestamp, three accelerations and three angular rates as doubles. The source '
      'requests 320-pixel image width and tracks at 160 by 120. Output is 13 doubles: position, '
      'quaternion in x,y,z,w order, camera-frame linear velocity and camera-frame angular velocity. '
      'Pose is relative to the first camera frame. Both inspected artifacts advertise simd128. '
      'Fuel measures metered execution work and is not a direct measurement of milliseconds or energy.')
card(.55, 2.0, 3.8, 3.65, 'INPUT', 'RGB camera frame\n\nIMU samples:\ntime, acceleration,\nangular velocity', size=22)
card(4.55, 2.0, 3.8, 3.65, 'WASM REACTOR', 'init(config)\n\nstep(frame, IMU)\n\nSIMD-enabled C++', size=22)
card(8.55, 2.0, 4.2, 3.65, 'OUTPUT: 13 VALUES', '3 position\n4 quaternion\n3 linear velocity\n3 angular velocity', size=22)
banner('A pose is returned every frame, even when vision work spans multiple frames.')

slide('The shared estimator predicts with IMU and corrects with vision', '02 / Common pipeline',
      '2_deterministic/solution.cpp; solution_ultra.cpp; 3_deterministic_hybrid/common/estimator.inc.',
      'Startup uses roughly 0.5 seconds of IMU to estimate gravity orientation and, when rest checks '
      'pass, gyro bias. At runtime gyro measurements propagate attitude; bias-corrected acceleration '
      'and gravity propagate velocity and position. A texture grid chooses small image patches. '
      'Gyro rotation predicts their locations, and Lucas–Kanade refines the matches. Rejected '
      'matches include weak texture, excessive residual and excessive correction. Matched bearings '
      'produce a translation direction and a parallax displacement proxy. An 18-state error-state '
      'EKF corrects position, velocity, attitude, accelerometer bias, gyro bias and cloned position. '
      'The slide gives the common architecture, not an assertion of exact compiler settings.')
steps = [('IMU', 'Attitude, velocity\nand position'), ('PATCHES', 'Texture ranking\n+ 8 × 8 templates'), ('TRACK', 'Gyro prediction\n+ LK refinement'), ('GEOMETRY', 'Direction\n+ displacement'), ('EKF', 'Fuse corrections\ninto state')]
for j, (label, content) in enumerate(steps):
    x=.55+j*2.46
    card(x, 2.15, 2.28, 2.6, label, content, size=17)
    if j<4: add(text(x+2.28, 3.1, .21, .4, '›', 23, TEAL, True))
add(text(.75, 5.15, 11.8, .8, '18 error states: position + velocity + attitude + two sensor biases + cloned position', 22, NAVY, True))
banner('The clone stores a past position so vision can constrain displacement over a window.')

slide('Vision estimates direction more directly than distance', '03 / Geometry behind both methods',
      'Related direction_update() / direction_update_short() implementations; PAR_SPEED default = 8.0.',
      'After rotation compensation, a predicted bearing and its measured bearing span a plane. '
      'Their cross product n is a normal perpendicular to camera displacement. Collecting normals '
      'gives M=sum(n n^T). The smallest-eigenvalue eigenvector gives the direction u that best '
      'satisfies n dot u = 0. A robust residual refit removes poor tracks. Cheirality resolves sign, '
      'with an additional nose-first flight prior near the optical axis. The scalar displacement '
      'proxy d0 = mean_parallax / focal_length * PAR_SPEED uses a fixed depth-like factor. '
      'Parallax and focal length are both in tracking pixels. This gives an approximate displacement '
      'in meters, not guaranteed metric scale. Low parallax triggers a small-displacement update.')
card(.55, 2.0, 6.0, 3.65, 'WHICH WAY?',
     'n = predicted bearing × measured bearing\n\nM = Σ n nᵀ\nu = smallest-eigenvalue direction of M\n\nRobust fitting rejects inconsistent tracks.', size=20)
card(6.75, 2.0, 6, 3.65, 'HOW FAR?',
     'd₀ = mean parallax × depth factor / f\n\nA fixed depth factor approximates\nunknown scene depth.\n\nThe scale model adjusts this approximation.', ORANGE, 19)
banner('A single camera leaves scene depth ambiguous; the IMU and priors help constrain motion.')

slide('translation_scale learns one bounded correction', '04 / Learned scale hybrid',
      'models/translation_scale/solution.cpp + weights.h; common/network.h; estimator.inc: HYBRID_MODE == 5.',
      'The wrapper selects HYBRID_MODE 5. Eight normalized estimator features enter an 8→8 ReLU→1 '
      'MLP. There are 64+8+8+1=81 learned weights and biases, plus feature normalization constants. '
      'The scalar output is a log multiplier, clamped to approximately plus or minus ln(2), then '
      'exponentiated. The resulting multiplier is bounded to about 0.5–2. The corrected displacement '
      'measurement is fused along u through the existing EKF. Existing noise scales with corrected '
      'displacement, so the measurement variance changes indirectly; this is not a separate learned '
      'confidence network. Patch selection, tracking and direction fitting remain classical. '
      'Weights and inference loops compile into C++; no Python inference runs in the WASM.')
for x, w, label, content in [(.55,3.65,'8 FEATURES','Estimator statistics\n→ normalize'), (4.4,3.65,'8 HIDDEN UNITS','Linear layer\n→ ReLU'), (8.25,4.5,'1 LOG CORRECTION','Linear output\n→ clamp → exp')]:
    card(x,2.0,w,2.5,label,content,size=22)
add(text(.8,4.95,11.8,.6,'s = exp(clamp(MLP(x), −ln 2, +ln 2))     →     d = s × d₀',25,NAVY,True))
banner('81 learned parameters change the displacement measurement entering the EKF.')

slide('The network uses motion statistics, not image pixels', '05 / Inputs and learning target',
      'estimator.inc: features[8]; common/network.h; train.py: translation_scale target and valid-window mask.',
      'The exact eight features are (parallax/f)*100, sqrt(q)*3, tracked_count/N_TRACK, '
      'inlier_count/N_TRACK, predicted displacement norm, speed/5, angular-speed norm, '
      'and time since clone/0.3. The network additionally standardizes these using saved means '
      'and inverse standard deviations. q is the direction-fit eigenvalue quality ratio. '
      'The training target is log of ground-truth displacement projected onto u divided by d0, '
      'clipped to ±ln(2). Windows must have positive along-direction displacement and sufficiently '
      'consistent direction. Ground truth supplies training labels only. The included training '
      'metadata may describe newer weights than these exact binaries; it is not a verified build manifest.')
card(.55,2,6,3.85,'EIGHT WINDOW FEATURES',
     'Parallax / focal length     •     fit residual\nTracked fraction                •     inlier fraction\nPredicted displacement     •     speed\nAngular speed                    •     window duration',size=20)
card(6.75,2,6,3.85,'SUPERVISED TARGET',
     'log(projected true displacement / d₀)\n\nTrain on valid, direction-consistent windows.\n\nAt inference, only sensor-derived statistics\nenter the model.',ORANGE,20)
banner('The network learns when the fixed depth approximation should grow or shrink.')

slide('ultra reduces the visual budget and stages expensive work', '06 / Deterministic compute reduction',
      '2_deterministic/solution_ultra.cpp: opening defines, ULTRA schedule, float covariance functions.',
      'The available ultra source defines ULTRA=1, ULTRA_SPLIT=1, RANK_SPLIT=4, SPLIT=3, '
      'KF_LEN=5, N_TRACK=9, MIN_TRACKS=4, GRID_X=12, GRID_Y=8 and P_FLOAT=1. '
      'It disables the vision gyro-bias update with ROT_FROM_VISION=0. It retains gyro bias in '
      'the estimator; disabling this visual correction does not remove IMU use. SIMD helps '
      'pixel and patch calculations. Covariance propagation is split across two calls; measurement '
      'rows are formed and applied on separate frames. The binary names float covariance helpers, '
      'consistent with this source family. Exact uf2 flags are unrecorded. Header fuel numbers '
      'are historical comments, not measurements of the provided artifact.')
card(.55,2,3.9,3.8,'SMALLER VISUAL BUDGET',
     '9 target patches\n12 × 8 candidate grid\n3 template / tracking subsets\n4 minimum valid tracks',ORANGE,21)
card(4.7,2,3.9,3.8,'CHEAPER STATE WORK',
     'Float32 covariance\nSIMD patch operations\nVision gyro-bias\ncorrection disabled',ORANGE,21)
card(8.85,2,3.9,3.8,'STAGED SCHEDULE',
     'Ranking: 4 frames\nPropagation: 2 stages\nDirection rows: deferred\nand split across frames',ORANGE,21)
banner('These are the related source defaults; the exact “uf2” compile flags are unverified.')

slide('The ultra schedule keeps one heavy stage on each frame', '07 / One steady-state window',
      'solution_ultra.cpp: step(), ULTRA branch; timeline derived from its opening source defaults.',
      'For the available defaults: H=1, R=4, S=3, C0=6, T0=11, D=14 and WIN=18. '
      'Phases 0–3 rank candidates. Phases 4–5 propagate covariance and clone position. '
      'Phases 6–8 cut the three template subsets. Phases 9–10 propagate covariance ahead of '
      'tracking. Phases 11–13 track subsets. Phase 14 computes direction and queues rows; '
      'phases 15–16 apply the row groups, and phase 17 applies the weak velocity prior. '
      'The final row stage also injects corrections. IMU integration and pose output continue '
      'every frame. The illustrated cycle is 18 delivered frames, not 18 IMU samples. '
      'At an assumed 20 camera Hz the full schedule spans 0.90 seconds; that is a cycle time, '
      'not the latency of each pose output. Compile-time overrides could change the schedule. '
      'The diagram uses equal-width stage groups; durations are given by their phase labels.')
groups=[('0–3','Rank',4,TEAL),('4–5','Propagate\n+ clone',2,NAVY),('6–8','Cut\ntemplates',3,TEAL),('9–10','Propagate\nahead',2,NAVY),('11–13','Track',3,TEAL),('14','Direction',1,ORANGE),('15–16','Apply\nrows',2,ORANGE),('17','Velocity\nprior',1,NAVY)]
x=.55
for nums,label,count,color in groups:
    w = 12.2/len(groups)
    add(rect(x,2.5,w-.04,1.5,color))
    add(text(x+.07,2.69,w-.16,.3,nums,17,WHITE,True))
    add(text(x+.07,3.22,w-.15,.65,label,11.5,WHITE,True))
    x+=w
add(rect(.55,4.25,12.2,.75,WHITE))
add(text(.78,4.46,11.75,.4,'Every phase: integrate IMU → update attitude / velocity / position → return pose',22,NAVY,True))
add(text(.75,5.35,11.9,.55,'18-frame cycle in the source defaults. Phase labels show duration; stage widths are schematic.',20,MUTED))
banner('Fuel is budgeted per frame: spreading work helps control the most expensive frame.',color=ORANGE)

slide('The methods optimize different parts of the same estimator', '08 / Side-by-side comparison',
      'Related source defaults; artifact sizes measured directly from wasm/*.wasm.',
      'The table compares source families, not a proven exact rebuild. The scale hybrid uses '
      'the normal baseline defaults of 20 target patches, a 16×11 candidate grid, and double '
      'covariance. Ultra uses 9 patches, a 12×8 grid and float covariance. The hybrid adds '
      'an 81-parameter MLP; ultra remains deterministic without a learned component. Both '
      'use compile-time control of schedules and thresholds. Exact artifact sizes are 60,239 '
      'and 56,555 bytes respectively, or 58.83 and 55.23 KiB. File size is separate from '
      'runtime fuel, memory usage, latency and accuracy. Neither approach establishes a '
      'winner without a matched evaluation.')
rows=[('Property','translation_scale family','ultra family'),('Primary change','Learn displacement scale','Reduce peak work per frame'),('Neural component','8 → 8 ReLU → 1; 81 parameters','None'),('Target patches / grid','20 / 16 × 11','9 / 12 × 8'),('Covariance precision','Float64','Float32'),('Fixed depth proxy','Multiplied by learned s','Retained'),('Exact artifact size','60,239 B  /  58.83 KiB','56,555 B  /  55.23 KiB')]
for i,row in enumerate(rows):
    y=1.95+i*.55
    add(rect(.55,y,12.2,.53,NAVY if i==0 else WHITE if i%2 else '#E5EDEE'))
    for x,w,val in zip([.75,4.05,8.5],[3.05,4.2,4.05],row):
        add(text(x,y+.13,w,.36,val,16 if i else 17,WHITE if i==0 else INK,i==0))
banner('Compare accuracy and compute on the same episodes, duration, runtime and fuel policy.')

slide('Read accuracy and compute metrics together', '09 / Evaluation and limitations',
      '3_deterministic_hybrid/public_60s_comparison.md (explicitly historical); source priors and gates.',
      'The repository historical table reports mean Sim(3) ATE 0.46748 m for the deterministic '
      'baseline and 0.40641 m for translation_scale on ten public 60-second episodes. '
      'However unaligned RMSE is 1.37939 m versus 2.00255 m: lower aligned error does not '
      'imply better metric trajectory accuracy. The report explicitly predates baseline '
      'adaptation and is not tied by hash to the supplied files. No matched verified ultra '
      'result was found. Sim(3) aligns rotation, translation and a global scale. Report '
      'unaligned error alongside it to expose scale issues. Measure maximum as well as '
      'mean fuel; include completion rate. Low texture/parallax, wrong motion sign, '
      'scene-depth shift and initialization while moving can degrade either method. '
      'Scale corrections are bounded and ultra has fewer tracks and slower visual corrections.')
card(.55,2,6,3.8,'HISTORICAL EXAMPLE — NOT THESE FILES',
     'Baseline → scale hybrid\n\nSim(3) ATE:  0.467 → 0.406 m\nUnaligned RMSE:  1.379 → 2.003 m\n\nAlignment can hide absolute-scale errors.',size=21)
card(6.75,2,6,3.8,'WHAT A MATCHED TEST MUST REPORT',
     'Aligned + unaligned trajectory error\nMaximum + mean fuel per frame\nEpisode completion rate\n\nTest weak texture, low parallax,\nfast turns and changes in scene depth.',ORANGE,21)
banner('No verified accuracy or fuel ranking is claimed for the two supplied binaries.')

slide('Two complementary ideas to remember', '10 / Takeaways',
      'Synthesis of the inspected source and artifacts; no new runtime benchmark performed.',
      'The learned-scale method adds a narrow, bounded learned measurement correction to '
      'a classical visual-inertial estimator. Ultra reduces the measurement budget and '
      'schedules heavy work across frames, trading visual update cadence and redundancy '
      'for lower peak compute. Both preserve inertial prediction and the camera-pose ABI. '
      'The methods are conceptually complementary, but no combined model is evaluated '
      'here. Use a hash-linked build and matched end-to-end benchmark before choosing '
      'between the supplied modules.')
card(.55,2,6,3.8,'TRANSLATION SCALE',
     'Learn a bounded distance correction.\n\nImprove the parallax-based measurement\nbefore it enters the filter.\n\nRisk: scene and motion domain shift.',size=20)
card(6.75,2,6,3.8,'ULTRA',
     'Spread work across multiple frames.\n\nUse fewer patches and stage heavy updates.\nIMU prediction continues every frame.\n\nRisk: fewer tracks and slower visual updates.',ORANGE,20)
banner('One changes a measurement; the other changes the budget and timing.')

slide('Evidence and reproducibility', 'Appendix / What was verified',
      'All references are local repository files; full paths, hashes and source notes in speaker_notes.md / evidence.json.',
      'The artifact manifest records full SHA-256 digests and parsed exports/custom metadata. '
      'Both copies in wasm/ and 2_deterministic/wasm/ have identical hashes for each name. '
      'The binary names show direction_update, kf_propagate and rank_slice functions; ultra '
      'also exposes float covariance helper names. Both advertise simd128 and Clang '
      '23.1.0-wasi-sdk. These observations support, but do not prove, mapping every '
      'source default to these exact artifacts. No build manifest was found for the '
      'suffixes normal_new or uf2, and no exact source rebuild was performed. '
      'The deck’s algorithm explanation therefore uses related local implementation '
      'families and labels exact artifact facts separately. For exact attribution, '
      'record source revision, weight hash, compiler command and artifact hash together.')
card(.55,2,6,3.95,'DIRECTLY VERIFIED IN THE ARTIFACTS',
     'Valid WASM header and export tables\nByte size and full SHA-256 digest\nSIMD target metadata\nMatching duplicate copies in both folders\n\nExact algorithm build flags: unrecorded',size=20)
card(6.75,2,6,3.95,'LOCAL SOURCE REFERENCES',
     '2_deterministic/solution_ultra.cpp\n3_deterministic_hybrid/\n  models/translation_scale/{solution.cpp, weights.h}\n  common/{estimator.inc, network.h}\n  train.py; public_60s_comparison.md\nsolution/runtime/native/viobench_abi.h',ORANGE,16)
banner('Speaker notes separate observed binary facts, source-derived details and historical results.')


def leb(b, p):
    v = shift = 0
    while True:
        x = b[p]; p += 1
        v |= (x & 127) << shift
        if x < 128:
            return v, p
        shift += 7


evidence = {'scope': 'Binary inspection and related source explanation; no exact rebuild or runtime benchmark.', 'artifacts': []}
for filename in ['translation_scale_normal_new.wasm', 'ultra_uf2.wasm']:
    b = (ROOT / 'wasm' / filename).read_bytes()
    assert b[:8] == b'\x00asm\x01\x00\x00\x00'
    item = dict(path='wasm/'+filename, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), exports=[], custom_sections=[])
    item['duplicate_matches'] = b == (ROOT/'2_deterministic'/'wasm'/filename).read_bytes()
    p=8
    while p<len(b):
        section=b[p]; p+=1
        length,p=leb(b,p); end=p+length
        if section==0:
            n,p=leb(b,p);item['custom_sections'].append(b[p:p+n].decode())
        elif section==7:
            count,p=leb(b,p)
            for _ in range(count):
                n,p=leb(b,p); name=b[p:p+n].decode();p+=n
                kind=b[p];p+=1;index,p=leb(b,p)
                item['exports'].append({'name':name,'kind':kind,'index':index})
        p=end
    evidence['artifacts'].append(item)
    names={x['name'] for x in item['exports']}
    assert {'memory','abi_version','alloc','init','step'} <= names

notes = ['# Translation scale and ultra WASM — speaker notes\n',
         'Created 16 November 2026. Twelve slides; approximately 12–15 minutes.\n',
         'Scope: code-informed explanations of the apparent implementation families. Exact filenames are not linked to a compiler command or source/weights revision by a local build manifest. No new runtime benchmark was run.\n']
notes += outline
notes += ['## Exact artifact evidence\n', '```json\n'+json.dumps(evidence,indent=2)+'\n```\n',
          '## Source paths\n',
          '- `2_deterministic/solution.cpp`\n- `2_deterministic/solution_ultra.cpp`\n- `3_deterministic_hybrid/models/translation_scale/solution.cpp`\n- `3_deterministic_hybrid/models/translation_scale/weights.h`\n- `3_deterministic_hybrid/common/estimator.inc`\n- `3_deterministic_hybrid/common/network.h`\n- `3_deterministic_hybrid/train.py`\n- `3_deterministic_hybrid/public_60s_comparison.md`\n- `../../runtime/native/viobench_abi.h` (relative to the Python examples root).\n']
(HERE/'speaker_notes.md').write_text('\n'.join(notes))
(HERE/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')

namespaces = ' '.join(f'xmlns:{k}="{v}"' for k,v in {
    'office':'urn:oasis:names:tc:opendocument:xmlns:office:1.0',
    'style':'urn:oasis:names:tc:opendocument:xmlns:style:1.0',
    'text':'urn:oasis:names:tc:opendocument:xmlns:text:1.0',
    'draw':'urn:oasis:names:tc:opendocument:xmlns:drawing:1.0',
    'fo':'urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0',
    'svg':'urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0',
    'presentation':'urn:oasis:names:tc:opendocument:xmlns:presentation:1.0',
    'dc':'http://purl.org/dc/elements/1.1/',
}.items())
content=[]
for i,(body,note) in enumerate(pages,1):
    note_xml=f'<presentation:notes><draw:frame presentation:class="notes" svg:x=".5in" svg:y="1in" svg:width="7in" svg:height="5in"><draw:text-box><text:p>{esc(note)}</text:p></draw:text-box></draw:frame></presentation:notes>'
    content.append(f'<draw:page draw:name="Slide_{i}" draw:master-page-name="Master">{body}{note_xml}</draw:page>')
xml=f'''<?xml version="1.0" encoding="UTF-8"?>
<office:document {namespaces} office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.presentation">
<office:meta><dc:title>Translation scale and ultra: visual-inertial odometry</dc:title></office:meta>
<office:styles/>
<office:automatic-styles>
<style:page-layout style:name="wide"><style:page-layout-properties fo:page-width="13.333in" fo:page-height="7.5in" style:print-orientation="landscape" fo:margin="0in"/></style:page-layout>
{''.join(styles)}
</office:automatic-styles>
<office:master-styles><style:master-page style:name="Master" style:page-layout-name="wide"/></office:master-styles>
<office:body><office:presentation>{''.join(content)}</office:presentation></office:body>
</office:document>'''
(HERE/'vio_wasm_explained.fodp').write_text(xml)
print(f'Created {len(pages)} slides, notes and evidence in {HERE}')
