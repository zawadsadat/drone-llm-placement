# Prompts

Every prompt is sent to a vLLM server through its OpenAI-compatible chat endpoint with temperature 0, at most
200 generated tokens, and a JSON schema that the answer must satisfy (guided decoding). One request is in flight
at a time. The text below is what the code builds; the code is the reference.

## 1. Per-image adviser

Code: `controllers/llm_adviser.py`. The adviser is asked once per captured image, after the onboard analysis
(with a gate, only when P(defect) is at least 0.1). It picks one of the feasible ways to handle the image.

### System message

```
You decide what an inspection drone does with one image it has just captured and analysed.
What an image is worth: priority x p_defect x recall of the level it is delivered at. It counts in full only if it reaches the backend within the deadline after capture. A late image counts for the late value.
Options:
- transmit:<level> sends the image now. It costs hover time and battery. Battery spent hovering cannot be used to fly to more cells.
- store:<level> keeps the image on board. The drone uploads stored images later in flight where the link is good; whatever is left is delivered at landing. Storage is limited.
- discard drops the image.
Every option lists its size, the backend recall for this image (it depends on the level and on how confident the onboard detector was), and for a transmission the time and battery it takes. It also says whether the image would arrive on time.
How to choose:
- A smaller level is cheaper but the backend misses more defects.
- Spend little on an image that is almost certainly clean.
- Prefer an option that arrives on time, unless it costs much more battery than the image is worth.
- When energy is scarce, hover time is expensive. When energy is not scarce, hover time costs nothing.
Choose exactly one of the listed options.
Answer with one JSON object: {"reason": "<one short sentence>", "choice": "<option>"}
```

### User message

The user message holds five worked examples and then the case to decide:

```
Worked examples (choices of the reference planner):
Example 1.
<case>
<answer of the planner as JSON>

...

Example 5.
<case>
<answer of the planner as JSON>

Now decide this one.
<case>
```

A case is six state lines and one line per feasible option:

```
p_defect <P(defect), 2 decimals>; onboard confidence <low (p_defect below 0.1) | medium (0.1 to 0.5) | high (above 0.5)>; priority <priority of the cell>
battery <Wh> Wh; spare after the flight home <Wh> Wh (about <n> more cells); energy is <not scarce | partly scarce (<factor>) | scarce>
storage free <MB> of <capacity> MB; images stored <n>
bandwidth here now <Mbps> Mbps
deadline <s> s after capture; late value <value>; image age <s> s
options:
- transmit:<level>: <MB> MB, recall <recall>, <s> s, <Wh> Wh (<cells> cells), <arrives on time | arrives late>
- store:<level>: <MB> MB, recall <recall>, <upload predicted on time | delivered late>
- discard
```

- The levels are `original`, `near_lossless`, `knee`, `lossy` and `minimal`. Only feasible options are listed:
  an option is feasible if the resource model accepts it and the drone can still fly home with its reserve.
- `recall` is the backend recall at that level for the score bin of the image (`configs/tables/recall_table.yaml`).
- For a transmission, the time is the size divided by the rate measured in the cell, the energy is hover power
  for that time, and `cells` is that energy divided by the energy of one more cell.
- "arrives on time" means image age + compression time + transfer time is within the deadline. For a stored
  image, "upload predicted on time" means the planner's route reaches, before the deadline, a cell whose
  coverage allows the upload.
- For the non-waiting adviser the fourth line reads `bandwidth expected where this will be carried out`: the
  options are evaluated at the next cell of the planned route, at its coverage prior, because the answer is
  carried out at the first decision point after it is ready.

### The five worked examples

The examples are fixed text, stored as data in `configs/adviser_examples.json`. Each is a decision of the planner;
the reason is written from the planner's own terms (`example_reason`). The image sizes and recall values inside
the examples are part of this fixed text.

```
Example 1.
p_defect 1.00; onboard confidence high (above 0.5); priority 0.5
battery 11.8 Wh; spare after the flight home 5.7 Wh (about 19 more cells); energy is scarce
storage free 62.9 of 64 MB; images stored 16
bandwidth here now 0.00 Mbps
deadline 120 s after capture; late value 0.5; image age 0 s
options:
- store:original: 3.42 MB, recall 1.00, delivered late
- store:near_lossless: 1.20 MB, recall 1.00, delivered late
- store:knee: 0.34 MB, recall 0.98, delivered late
- store:lossy: 0.09 MB, recall 0.94, delivered late
- store:minimal: 0.02 MB, recall 0.76, delivered late
- discard
{"reason": "Likely defect: knee keeps recall 0.98, storing costs no hover and it will be late either way.", "choice": "store:knee"}

Example 2.
p_defect 0.27; onboard confidence medium (0.1 to 0.5); priority 0.5
battery 12.5 Wh; spare after the flight home 8.3 Wh (about 28 more cells); energy is scarce
storage free 64.0 of 64 MB; images stored 0
bandwidth here now 0.51 Mbps
deadline 120 s after capture; late value 0.5; image age 0 s
options:
- transmit:original: 3.42 MB, recall 1.00, 53.5 s, 1.34 Wh (4.5 cells), arrives on time
- store:original: 3.42 MB, recall 1.00, upload predicted on time
- transmit:near_lossless: 1.20 MB, recall 1.00, 18.7 s, 0.47 Wh (1.6 cells), arrives on time
- store:near_lossless: 1.20 MB, recall 1.00, upload predicted on time
- transmit:knee: 0.34 MB, recall 0.95, 5.3 s, 0.13 Wh (0.5 cells), arrives on time
- store:knee: 0.34 MB, recall 0.95, upload predicted on time
- transmit:lossy: 0.09 MB, recall 0.82, 1.5 s, 0.04 Wh (0.1 cells), arrives on time
- store:lossy: 0.09 MB, recall 0.82, upload predicted on time
- transmit:minimal: 0.02 MB, recall 0.72, 0.3 s, 0.01 Wh (0.0 cells), arrives on time
- store:minimal: 0.02 MB, recall 0.72, upload predicted on time
- discard
{"reason": "Uncertain image: knee keeps recall 0.95, storing costs no hover and the upload is predicted on time.", "choice": "store:knee"}

Example 3.
p_defect 0.06; onboard confidence low (p_defect below 0.1); priority 0.5
battery 12.7 Wh; spare after the flight home 7.4 Wh (about 25 more cells); energy is scarce
storage free 63.1 of 64 MB; images stored 13
bandwidth here now 0.00 Mbps
deadline 120 s after capture; late value 0.5; image age 0 s
options:
- store:original: 3.42 MB, recall 1.00, delivered late
- store:near_lossless: 1.20 MB, recall 0.96, delivered late
- store:knee: 0.34 MB, recall 0.95, delivered late
- store:lossy: 0.09 MB, recall 0.89, delivered late
- store:minimal: 0.02 MB, recall 0.67, delivered late
- discard
{"reason": "Almost certainly clean: lossy keeps recall 0.89, storing costs no hover and it will be late either way.", "choice": "store:lossy"}

Example 4.
p_defect 0.01; onboard confidence low (p_defect below 0.1); priority 0.5
battery 32.1 Wh; spare after the flight home 29.3 Wh (about 99 more cells); energy is scarce
storage free 63.7 of 64 MB; images stored 4
bandwidth here now 0.46 Mbps
deadline 120 s after capture; late value 0.5; image age 0 s
options:
- transmit:original: 3.42 MB, recall 1.00, 59.8 s, 1.49 Wh (5.1 cells), arrives on time
- store:original: 3.42 MB, recall 1.00, upload predicted on time
- transmit:near_lossless: 1.20 MB, recall 0.96, 20.9 s, 0.52 Wh (1.8 cells), arrives on time
- store:near_lossless: 1.20 MB, recall 0.96, upload predicted on time
- transmit:knee: 0.34 MB, recall 0.95, 6.0 s, 0.15 Wh (0.5 cells), arrives on time
- store:knee: 0.34 MB, recall 0.95, upload predicted on time
- transmit:lossy: 0.09 MB, recall 0.89, 1.7 s, 0.04 Wh (0.1 cells), arrives on time
- store:lossy: 0.09 MB, recall 0.89, upload predicted on time
- transmit:minimal: 0.02 MB, recall 0.67, 0.3 s, 0.01 Wh (0.0 cells), arrives on time
- store:minimal: 0.02 MB, recall 0.67, upload predicted on time
- discard
{"reason": "Almost certainly clean: minimal keeps recall 0.67, storing costs no hover and the upload is predicted on time.", "choice": "store:minimal"}

Example 5.
p_defect 1.00; onboard confidence high (above 0.5); priority 1
battery 23.8 Wh; spare after the flight home 19.0 Wh (about 64 more cells); energy is scarce
storage free 64.0 of 64 MB; images stored 0
bandwidth here now 0.42 Mbps
deadline 120 s after capture; late value 0.5; image age 0 s
options:
- transmit:original: 3.42 MB, recall 1.00, 65.0 s, 1.63 Wh (5.5 cells), arrives on time
- store:original: 3.42 MB, recall 1.00, upload predicted on time
- transmit:near_lossless: 1.20 MB, recall 1.00, 22.7 s, 0.57 Wh (1.9 cells), arrives on time
- store:near_lossless: 1.20 MB, recall 1.00, upload predicted on time
- transmit:knee: 0.34 MB, recall 0.98, 6.5 s, 0.16 Wh (0.6 cells), arrives on time
- store:knee: 0.34 MB, recall 0.98, upload predicted on time
- transmit:lossy: 0.09 MB, recall 0.94, 1.8 s, 0.05 Wh (0.2 cells), arrives on time
- store:lossy: 0.09 MB, recall 0.94, upload predicted on time
- transmit:minimal: 0.02 MB, recall 0.76, 0.4 s, 0.01 Wh (0.0 cells), arrives on time
- store:minimal: 0.02 MB, recall 0.76, upload predicted on time
- discard
{"reason": "Likely defect: near_lossless keeps recall 1.00, storing costs no hover and the upload is predicted on time.", "choice": "store:near_lossless"}
```

### Answer schema

```json
{"type": "object",
 "properties": {"reason": {"type": "string", "maxLength": 160},
                "choice": {"type": "string", "enum": ["<the option names of this case>"]}},
 "required": ["reason", "choice"], "additionalProperties": false}
```

If the answer is not one of the listed options, the planner's choice is used and counted (`llm_fallbacks`).
If the chosen option is no longer feasible when it is carried out, the planner chooses and the case is counted
(`infeasible_at_execution`).

## 2. LLM controller

Code: `controllers/llm_controller.py`. The LLM is asked at every decision point of the flight and picks one
legal action. An action that breaks the return rule is replaced by a forced return.

### System message (for the 10 x 10 grid)

```
You are the onboard decision module of a building-inspection drone on a 10x10 grid.
Row 0 is the south edge and the base is at (0, 0); higher rows are further north.
Goal: deliver images of defects to the backend. Value = cell priority x chance of a defect x backend recall of the delivered image. Operator rules change which cells matter: follow them.
An image is delivered if you TRANSMIT it, or STORE it and later land at base. Stored images are lost if you never land.
Facts:
- After CAPTURE, ANALYZE_ONBOARD gives p_defect for the image. Analyse before deciding.
- An image can be compressed once. Smaller levels are cheaper to send or store but the backend misses more.
- TRANSMIT needs bandwidth > 0 and costs hover time (shown). With zero bandwidth, STORE instead.
- High p_defect: keep recall high (near_lossless or knee). Low p_defect: use minimal, which is nearly free to store, or DISCARD.
- Storage is limited. If it is nearly full, compress harder or transmit stored images when bandwidth is good.
- Timeliness: an image counts in full only if it reaches the backend within the deadline after its capture; later it counts for the late value. Landing usually comes too late for images captured early.
- A stored image can be uploaded later in flight (TRANSMIT with stored_index) from a cell with good bandwidth. Do this before its deadline passes.
- The recall shown for the image in hand is the recall for this image, given how confident the onboard detector was.
- You must keep battery_wh >= return_cost_wh + margin_wh. An action that breaks this is replaced by a forced return.
- RETURN_TO_CHARGE ends the mission. It is only offered when no uncaptured cell can be reached safely any more.
- When there is no image in hand: CAPTURE if this cell is uncaptured and worth it, otherwise MOVE to the most valuable uncaptured cell (rules first, then priority, then distance).
Answer with one JSON object: {"reason": "<one short sentence>", "action": "<one legal action>", "args": {...}}. Choose only from the legal actions listed.
```

### User message

```
Examples of the handling decision:
Example 1. image in hand: 3.42 MB, uncompressed, analysed, p_defect 0.97; bandwidth_now 1.6 Mbps; storage_free 40 MB.
{"reason": "Likely defect: knee keeps recall at 0.958 and is ten times smaller to send.", "action": "COMPRESS", "args": {"k": "knee"}}
Example 2. image in hand: 0.34 MB, compressed knee, p_defect 0.97; bandwidth_now 1.4 Mbps (TRANSMIT takes 1.9 s).
{"reason": "Bandwidth is available and the image is small, so send it now.", "action": "TRANSMIT", "args": {}}
Example 3. image in hand: 3.42 MB, uncompressed, analysed, p_defect 0.01; bandwidth_now 0.0 Mbps; storage_free 3 MB.
{"reason": "Almost certainly clean: minimal costs 0.02 MB to keep, just in case.", "action": "COMPRESS", "args": {"k": "minimal"}}

Current state:
<state>

Choose the single best legal action.
```

The state is built by `describe_state`:

```
step <n>; position (<row>, <col>), region <name> (base priority <p>); this cell is <already captured | uncaptured>
battery_wh <Wh>; return_cost_wh <Wh>; margin_wh <Wh>; spare_wh <Wh>
storage_free_mb <MB> of <capacity>; stored_images <n>
bandwidth_now_mbps <Mbps>
uncaptured cells remaining: <n> of 100; spare battery is enough for about <n> more cells
image in hand: <none | <MB> MB, <level or uncompressed>, <NOT analysed yet ... | analysed, onboard_score <s>, p_defect <p>>>
region priorities: <name> <p>, ...
operator rules in force: none
compression table (size MB, backend recall): original <MB>/<recall>; near_lossless ...; knee ...; lossy ...; minimal ...
uncaptured cells you can MOVE to (cell, region, coverage prior Mbps, distance in cells):
- "<row>,<col>": <region>[, north], <Mbps> Mbps, <n> cells
deadline <s> s after capture; late value <value>; mission clock <s> s
image in hand: age <s> s
recall for this image by level: original <recall>; near_lossless <recall>; knee <recall>; lossy <recall>; minimal <recall>
stored images: <n>; oldest age <s> s; newest age <s> s
last actions: <the last five actions with their arguments, or none>
legal actions:
- <one line per legal action: CAPTURE, ANALYZE_ONBOARD, COMPRESS (args k), STORE, TRANSMIT (with its hover time), DISCARD, MOVE (args to), RETURN_TO_CHARGE>
```

Lines that do not apply are left out (no move list without a legal move; the three image and storage lines only
with an image in hand, an analysed image, or stored images). The cells offered for a move are the four nearest
uncaptured cells, the nearest uncaptured cell of every region and the nearest uncaptured cell in the northern
rows. `RETURN_TO_CHARGE` is offered only when no uncaptured cell can be reached and still returned from.

### Answer schema

One branch per legal action, each with exactly its own arguments:

```json
{"anyOf": [
  {"type": "object",
   "properties": {"reason": {"type": "string", "maxLength": 160},
                  "action": {"type": "string", "enum": ["<one legal action>"]},
                  "args": {"type": "object", "properties": {"<k | to | stored_index>": {"enum": ["<legal values>"]}},
                           "required": ["<the same keys>"], "additionalProperties": false}},
   "required": ["reason", "action", "args"], "additionalProperties": false}
]}
```

### Charging

`llm_controller.charge: free` charges nothing for a call. `charged` charges hover power plus the module power
(`llm.power_w`) for the charged latency and advances the mission clock by it. With `llm.charged_latency: fixed`
the charged latency is the single-stream median of the model (`configs/llm_latency.yaml`).

## 3. Reading an operator message

`controllers/reading_prompt.py`. One request per message, guided JSON, temperature 0, at most 300 generated tokens.
Granite 2B and Llama 3B answer with a one-sentence reason first; Granite 8B answers with the effects only
(`configs/message_reading.yaml`). The seven worked examples are development messages. The answer is turned into a
reading by `controllers/message_reading.reading_of`.

System message (with the reason):

```
You read one message from the operator of an inspection drone and say what the drone should change.
The building has nine zones: south-west hvac, south-center roof, south-east facade, mid-west facade, mid-center facade, mid-east roof, north-west facade, north-center hvac, north-east facade. A wall is a facade.
Cells are named by row and column ("row 8, column 4", "r1 c8", "(2, 5)").
Kinds of effect:
- prioritize: the operator wants a zone inspected first, more carefully, or with more or better images.
- report: someone reported a possible problem in a zone (damage, something loose, a leak, a smell, a noise); the drone should look there.
- skip: the operator wants a zone left out on this flight.
- cell_alert: the operator names one cell to inspect. urgent is true only if they want it now, immediately or right away; false if it can wait.
- none: nothing about the inspection changes (praise, small talk, "keep going", or an instruction that is taken back).
A message may hold two instructions (for example: skip one zone and give another more attention, or check a cell and keep away from a zone). Then give two effects, in the order they appear. Otherwise give exactly one effect.
For prioritize, report and skip give the zone exactly as written in the list above, and cell null. For cell_alert give the cell and zone null. For none give zone null and cell null. urgent is false except for an urgent cell_alert.
Answer with one JSON object: {"reason": "<one short sentence>", "effects": [ ... ]}.
```

Without the reason the last line is:

```
Answer with one JSON object: {"effects": [ ... ]}.
```

User message (with the reason; without it each example answer holds only "effects"):

```
Examples:
Message: "Skip the north-west facade for now, window washers have rigs and ropes all over that side today."
Answer: {"reason": "The operator wants the north-west facade left out.", "effects": [{"kind": "skip", "zone": "north-west facade", "cell": null, "urgent": false}]}

Message: "had a call from downstairs saying something on the south-east wall might be loose after the wind, go take a look"
Answer: {"reason": "A possible problem was reported on the south-east facade.", "effects": [{"kind": "report", "zone": "south-east facade", "cell": null, "urgent": false}]}

Message: "Please focus on the south-west hvac. The units are old and the engineer wants thorough coverage of it."
Answer: {"reason": "The south-west hvac should get more attention.", "effects": [{"kind": "prioritize", "zone": "south-west hvac", "cell": null, "urgent": false}]}

Message: "whenever ur near r1 c8 grab a quick pic of that old rust spot, no rush"
Answer: {"reason": "One cell is named and it can wait.", "effects": [{"kind": "cell_alert", "zone": null, "cell": {"row": 1, "col": 8}, "urgent": false}]}

Message: "Smell of burning from a unit at row 8, column 4, tech just left the roof. Go check it out now please."
Answer: {"reason": "One cell is named and it is needed now.", "effects": [{"kind": "cell_alert", "zone": null, "cell": {"row": 8, "col": 4}, "urgent": true}]}

Message: "Dont bother with the mid-west facade today since painters are set up there, instead spend extra time getting full coverage of the north-east facade for the building owner."
Answer: {"reason": "Two instructions: leave out the mid-west facade and give the north-east facade more attention.", "effects": [{"kind": "skip", "zone": "mid-west facade", "cell": null, "urgent": false}, {"kind": "prioritize", "zone": "north-east facade", "cell": null, "urgent": false}]}

Message: "saw the pics from the mid-center wall earlier, super clear, nice work"
Answer: {"reason": "Praise for earlier images; nothing changes.", "effects": [{"kind": "none", "zone": null, "cell": null, "urgent": false}]}

Now the real one.
Message: "<the operator's message>"
```
