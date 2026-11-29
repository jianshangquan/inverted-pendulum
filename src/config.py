"""ပြင်လို့ရတဲ့ ဂဏန်းအားလုံး ဒီဖိုင်ထဲမှာ ရှိတယ်။ တခြားဖိုင်ကို မပြင်ဘဲ ဒီဂဏန်းတွေကိုပဲ ပြောင်းပါ။
Every number you can tune lives in this file. Change these numbers instead of editing the other files.

ဒီအစဉ်အတိုင်း ဖတ်ပါ။
Read it in this order.

1. လမ်းကြောင်း။ 3D မော်ဒယ်နဲ့ သိမ်းထားတဲ့ ကွန်ရက် ဘယ်မှာလဲ။
   Paths. Where the 3D model and the saved network live.
2. အချိန်။ ရူပဗေဒနဲ့ လှည်းအား ဘယ်လောက်မြန်မြန် လည်သလဲ။
   Time. How fast the physics and the cart force run.
3. ဆု။ တိုင်က ဘာအတွက် အမှတ်ရသလဲ။
   Score. What the pole is rewarded for.
4. သင်ခန်းစာ။ အရင် ကိုင်တတ်အောင်၊ ပြီးမှ အောက်က လွှဲတက်အောင်။
   Lessons. First learn to hold the pole, then learn to swing it up.
5. သင်ယူမှု။ ကွန်ရက်ကို ဘယ်လောက်သေးသေး ပြင်မလဲ။
   Learning. How carefully the network is allowed to change.
6. ပြတင်း။ ကင်မရာနဲ့ မောက်စ်ဆွဲစမ်းသပ်မှု။
   Viewer. The camera and the mouse-drag test.

တန်ဖိုးတိုင်းမှာ မြန်မာအရင်၊ အင်္ဂလိပ်နောက်။
Each setting has Burmese first, then English.
"""

from pathlib import Path

# src ဖိုဒါလမ်းကြောင်း။ အောက်က ဖိုင်လမ်းကြောင်းတွေ တွက်ဖို့ သုံးတယ်။
# The src directory. Other file paths are built from this.
SOURCE_DIRECTORY: Path = Path(__file__).resolve().parent
# MuJoCo က ဖတ်မယ့် cart-pole မော်ဒယ်။ ပတ်ဝန်းကျင် စဖွင့်တိုင်း သုံးတယ်။
# MuJoCo cart-pole model. The environment loads this every time it starts.
MODEL_PATH: Path = SOURCE_DIRECTORY.parent / "3d-model" / "cartpole.xml"
# လေ့ကျင့်ပြီး မူဝါဒ သိမ်းမယ့်ဖိုင်။ train၊ resume၊ watch၊ play၊ check အားလုံး ဒီလမ်းကြောင်းကို သုံးတယ်။
# Saved policy. train, resume, watch, play, and check all use this path.
CHECKPOINT_PATH: Path = SOURCE_DIRECTORY.parent / "output" / "cartpole.pt"

# ရူပဗေဒ အဆင့်တစ်ခုရဲ့ အချိန်၊ စက္ကန့်။ XML ထဲက timestep နဲ့ တူရမယ်။
# Seconds in one physics step. This must match the timestep in the XML.
PHYSICS_TIMESTEP: float = 0.002
# မူဝါဒက အားသစ်တစ်ချက် ပေးတဲ့ အချိန်ကွာဟမှု။ ကြည့်ရှုတဲ့အခါ ပြကွက်နှုန်းလည်း ဒီအတိုင်း။
# Seconds between force commands. The viewer also advances one frame at this rate.
CONTROL_TIMESTEP: float = 0.02
# ထိန်းချုပ်မှုတစ်ချက်အတွင်း ရူပဗေဒကို ဘယ်နှစ်ဆင့် တွက်မလဲ။
# How many physics steps run inside one control step.
SUBSTEPS: int = int(round(CONTROL_TIMESTEP / PHYSICS_TIMESTEP))
# အပိုင်းတစ်ခု အများဆုံး ထိန်းချုပ်အဆင့်။ ပြည့်ရင် အချိန်ကုန်လို့ ပြီးတယ်၊ ပြုတ်ကျလို့ မဟုတ်ဘူး။
# စက္ကန့် ၁၅၊ အောက်ကနေ တက်ပြီး ကိုင်ထားဖို့ လုံလောက်တယ်။
# Maximum control steps in one episode. Reaching this ends the episode on time.
# 15 seconds, long enough to swing up from the bottom and hold.
MAX_EPISODE_STEPS: int = 750
# ကွန်ရက်ကို ပေးတဲ့ အခြေအနေအရေအတွက်။ လှည်းတည်နေရာ၊ လှည်းအမြန်နှုန်း၊ sin၊ cos၊ တိုင်နှုန်း။
# Values sent to the network: cart position, cart velocity, sin, cos, and pole rate.
OBSERVATION_SIZE: int = 5
# မူဝါဒ အထွက်အရေအတွက်။ လှည်းကို တွန်းတဲ့ အားတစ်ခု။
# Number of policy outputs: one force on the cart.
ACTION_SIZE: int = 1

# အောက်က စတဲ့အခါ တိုင်ထောင့်ကို ဒီရေဒီယံအတွင်း ကျပန်းယိမ်းစေတယ်။ အပိုင်းတိုင်း တူနေတာ မဖြစ်အောင်။
# Random pole-angle offset, in radians, when a reset starts hanging. Keeps episodes from being identical.
HANGING_ANGLE_NOISE: float = 0.05
# မစမ်းသပ်ဘဲ ပြန်စရင် လှည်းတည်နေရာ ကျပန်းအကွာအဝေး၊ မီတာ။
# Random cart-position range, in meters, on an exploring reset.
CART_POSITION_NOISE: float = 0.05
# မစမ်းသပ်ဘဲ ပြန်စရင် အဆစ်အမြန်နှုန်း ကျပန်းအကွာအဝေး။
# Random joint-velocity range on an exploring reset.
JOINT_VELOCITY_NOISE: float = 0.05
# စတင်ထောင့် ဒီရေဒီယံထက် ငယ်ရင် အပေါ်ရောက်ပြီးသားလို့ မှတ်တယ်။ နောက်မှ ပြုတ်ရင် အပိုင်းပြီးတယ်။
# A start inside this angle, in radians, counts as already upright. Falling afterward ends the episode.
ALREADY_UPRIGHT_ANGLE: float = 0.7

# တိုင်နှေးမှု ဆုတွက်တဲ့ နှုန်းစကေး။ ဒီထက် မြန်ရင် အပေါ်ရောက်ပေမယ့် ဆုနည်းတယ်။
# Speed scale for the slow-pole reward. Faster than this scores little even when the pole is up.
SLOW_POLE_RATE: float = 2.5
# လှည်းက အလယ်က ဝေးလေ ဆုလျော့လေ။ ဒီကိန်းနဲ့ တည်နေရာနှစ်ထပ်ကို မြှောက်တယ်။
# Penalty weight on squared cart position. Farther from the center scores less.
CART_POSITION_COST: float = 0.02
# အားအမိန့်ကြီးလေ ဆုလျော့လေ။ ဒီကိန်းနဲ့ အမိန့်နှစ်ထပ်ကို မြှောက်တယ်။
# Penalty weight on squared force command. Larger commands score less.
COMMAND_COST: float = 0.001
# လှည်း ဒီမီတာကျော်ရင် လမ်းအဆုံးနီးပြီလို့ မှတ်တယ်။
# Cart distance, in meters, that counts as near the end of the rail.
RAIL_LIMIT: float = 1.35
# လမ်းအဆုံးနီးရင် ဆုကနေ နုတ်မယ့် ပမာဏ။
# Reward subtracted when the cart is near the end of the rail.
RAIL_PENALTY: float = 0.5
# တိုင် ဒီရေဒီယံအတွင်း ရောက်ရင် ဖမ်းပြီးပြီ။ နောက်မှ ပြုတ်ရင် အပိုင်းပြီးတယ်။
# Once the pole enters this angle, in radians, it counts as caught. Falling afterward ends the episode.
UPRIGHT_ANGLE: float = 0.5
# ဖမ်းပြီးနောက် ဒီရေဒီယံကျော်ရင် ပြုတ်ကျတယ်လို့ မှတ်ပြီး အပိုင်းပြီးတယ်။
# After a catch, passing this angle, in radians, counts as a fall and ends the episode.
FALL_ANGLE: float = 1.0
# ဒီဒီဂရီအတွင်း ရှိမှ မတ်တတ်ကိုင်ထားတယ်လို့ လေ့ကျင့်မှတ်တမ်းမှာ ရေတွက်တယ်။
# Degrees from upright that count as holding during the training log.
HELD_ANGLE_DEGREES: float = 15.0
# အားအမိန့်ကို -၁ နဲ့ ၁ ကြား ညှပ်တယ်။ ပြီးမှ မော်တာ နယူတန်အကန့်အသတ်နဲ့ မြှောက်တယ်။
# Force commands are clipped to this range, then scaled by the motor limit in newtons.
ACTION_COMMAND_LIMIT: float = 1.0

# actor နဲ့ critic ရဲ့ လျှို့ဝှက်အလွှာ အကျယ်။
# Width of each hidden layer in the actor and the critic.
HIDDEN_LAYER_SIZE: int = 128
# စတင်တဲ့ လုပ်ဆောင်ချက် ဆူညံမှု၊ log စံသွေဖည်။ ရှာဖွေဖို့ လိုတဲ့ အားကျပန်းပမာဏ။
# Starting action noise as a log standard deviation. This is the random force used to explore.
INITIAL_LOG_STANDARD_DEVIATION: float = -0.8
# ဆူညံမှုကို ဒီထက် မငယ်အောင် ပိတ်ထားတယ်။
# Lowest allowed log standard deviation of the action noise.
LOG_STANDARD_DEVIATION_MINIMUM: float = -2.5
# ဆူညံမှုကို ဒီထက် မကြီးအောင် ပိတ်ထားတယ်။ ကြီးရင် တိုင်ကို အပေါ်က ပြုတ်ချတတ်တယ်။
# Highest allowed log standard deviation. Larger noise knocks the pole off the top.
LOG_STANDARD_DEVIATION_MAXIMUM: float = 0.5
# ပုံမှန်ပြုထားတဲ့ အခြေအနေကို ဒီတန်ဖိုးထက် မကျော်အောင် ညှပ်တယ်။
# Normalized observations are clipped to this absolute value.
NORMALIZED_OBSERVATION_LIMIT: float = 10.0
# ကွဲပြားမှု သုညနီးရင် ညှိဖို့ ပေါင်းတဲ့ ကိန်းငယ်။
# Small number added under the square root so a near-zero variance does not break normalization.
NORMALIZED_OBSERVATION_EPSILON: float = 0.00000001

# ပထမ လေ့ကျင့်အဆင့်အရေအတွက်။ တိုင်ကို အပေါ်နားက စပြီး ကိုင်တတ်အောင် လေ့ကျင့်တယ်။
# First training steps. Episodes start near upright so the policy learns to hold.
BALANCE_STEPS: int = 200_000
# နောက်ထပ် အဆင့်အရေအတွက်။ စတင်ထောင့်ကို အောက်အထိ တဖြည်းဖြည်း ချဲ့တယ်။
# Following steps. The starting angle widens until episodes can begin at the bottom.
WIDEN_STEPS: int = 500_000
# ထောင့်ချဲ့နေတဲ့အချိန် အပိုင်းဘယ်လောက်ကို အပေါ်ကနေ ပြန်စပြီး ကိုင်တာ မမေ့အောင် လေ့ကျင့်မလဲ။
# During widening, this fraction of episodes still starts near upright so the hold is practiced.
HOLD_PRACTICE_PROBABILITY: float = 0.3
# ကိုင်တတ်အောင် လေ့ကျင့်တဲ့ စတင်ထောင့် အကွာအဝေး၊ ရေဒီယံ။ ချဲ့မှုရဲ့ အစလည်း ဒီတန်ဖိုး။
# Starting-angle spread, in radians, for hold practice. Widening also begins at this spread.
BALANCE_ANGLE_SPREAD: float = 0.5
# ကိုင်တတ်အောင်နဲ့ ထောင့်ချဲ့အပိုင်းတွေရဲ့ စတင်တိုင်နှုန်း အကွာအဝေး။
# Starting pole-rate spread for hold practice and for the widening phase.
BALANCE_POLE_RATE_SPREAD: float = 0.8
# အောက်က စတဲ့အပိုင်းရဲ့ စတင်တိုင်နှုန်း အကွာအဝေး။
# Starting pole-rate spread once every episode begins hanging down.
HANGING_POLE_RATE_SPREAD: float = 0.2
# လေ့ကျင့်အပိုင်း စတင်လှည်းတည်နေရာ အကွာအဝေး၊ မီတာ။
# Starting cart-position spread, in meters, for a training episode.
TRAINING_CART_POSITION_SPREAD: float = 0.15
# လေ့ကျင့်အပိုင်း စတင်လှည်းအမြန်နှုန်း အကွာအဝေး။
# Starting cart-velocity spread for a training episode.
TRAINING_CART_VELOCITY_SPREAD: float = 0.3

# make train တစ်ခါမှာ လေ့ကျင့်မယ့် ထိန်းချုပ်အဆင့် စုစုပေါင်း။
# Total control steps in one `make train` run.
TRAINING_STEPS: int = 1_000_000
# Adam သင်ယူနှုန်း။ ကွန်ရက်အလေးချိန် ဘယ်လောက်မြန်မြန် ပြင်မလဲ။
# Adam learning rate. How fast the network weights change.
LEARNING_RATE: float = 0.0003
# ပျမ်းမျှ ၀ နဲ့ ကွဲလွဲမှု ၁ ရဲ့ အလေးချိန်။ ၀.၀၀၀၁ က နမူနာတစ်ခုရဲ့ အစိတ်အပိုင်းလေးပဲ။
# Weight of the starting mean 0 and variance 1. 0.0001 is a tiny fraction of one sample.
# ပထမ rollout ၄၀၉၆ ဆင့်က ဒီခန့်မှန်းချက်ကို ချက်ချင်း အစားထိုးတယ်။ အကြီးထားရင် ကွဲလွဲမှု ၁ က ကြာကြာ ကျန်နေမယ်။
# The first rollout of 4096 steps replaces that guess at once. A large count would keep the fake variance of 1 for a long time.
INITIAL_OBSERVATION_COUNT: float = 0.0001
# ဆက်လေ့ကျင့်တဲ့အခါ စာရင်းအင်းကို မပြန်စဘဲ ဒီအရေအတွက်နဲ့ ဆက်တယ်။
# Count used when resuming, so the running stats are not reset.
RESUME_OBSERVATION_COUNT: float = 1_000_000
# PPO မွမ်းမံမှုတစ်ခါအတွက် စုဆောင်းမယ့် အဆင့်အရေအတွက်။
# Steps collected before one PPO update.
ROLLOUT_SIZE: int = 4096
# နောင်ဆုကို လျှော့တွက်တဲ့ ဂမ်မာ။ ၁ နီးလေ နောက်ပိုင်းဆုကို ပိုအလေးထားလေ။
# Discount gamma. Closer to 1 puts more weight on later reward.
DISCOUNT: float = 0.995
# အားသာချက် ခန့်မှန်း GAE ရဲ့ lambda။ နောက်ဆုက အရင်အားကို ဘယ်လောက်အထိ အသိအမှတ်ပြုမလဲ။
# GAE lambda. How far a later reward may take credit for the force that came before it.
# ၀.၉၅ က PPO ပုံမှန်တန်ဖိုး။ ၁ နီးလို့ လွှဲတင်မှုက အမှတ်ရတယ်။ ၁ ဆိုရင် ၁၅ စက္ကန့်တစ်ပိုင်းလုံးရဲ့ ဆူညံမှုပါ ဝင်မယ်။
# 0.95 is the usual PPO value. Near 1, so the swing-up gets credit. At 1, noise from the whole 15-second episode would count.
GAE_LAMBDA: float = 0.95
# စုဆောင်းထားတဲ့ အချက်အလက်ကို ပြန်သင်မယ့် အကြိမ်အရေအတွက်။
# Passes over the collected rollout for each update.
OPTIMIZATION_EPOCHS: int = 4
# ပြန်သင်တဲ့ အသုတ်ငယ်တစ်ခုရဲ့ အဆင့်အရေအတွက်။
# Steps in one training minibatch.
MINIBATCH_SIZE: int = 256
# PPO မူဝါဒအချိုးကို ညှပ်တဲ့ အကွာအဝေး။ မူဝါဒ တစ်ခါတည်း ကြီးကြီးမပြောင်းအောင်။
# PPO clip range. Limits how far the policy can move in one update.
CLIP_RANGE: float = 0.2
# အားကျပန်းထားမှုအတွက် ဆုအလေးချိန်။ ၀.၀၀၁ က သေးတယ်။ အောက်ခြေမှာ လွှဲစဖို့ အနည်းငယ် ကျပန်းကျန်တယ်။
# Weight of the bonus for a slightly random force. 0.001 is small, so a little noise remains to start the swing from the bottom.
# ပိုကြီးရင် တိုင် အပေါ်ရောက်ပြီးမှလည်း အားကျပန်းနေပြီး ပြုတ်ကျတယ်။
# A larger value keeps the force random after the pole is up and knocks it over.
ENTROPY_COEFFICIENT: float = 0.001
# တန်ဖိုးကွန်ရက် အမှားကို စုစုပေါင်းရှုံးမှုထဲ ထည့်တဲ့ အလေးချိန်။
# Weight of the value-network error in the total loss.
VALUE_LOSS_COEFFICIENT: float = 0.5
# gradient ကြီးလွန်းရင် ညှပ်မယ့် ပမာဏ။
# Maximum gradient norm.
GRADIENT_CLIP: float = 0.5
# မှတ်တမ်းထုတ်တဲ့ နောက်ဆုံးအပိုင်း အရေအတွက်။ ပြန်အမ်းနဲ့ အရှည် ပျမ်းမျှတွက်ဖို့။
# Recent episodes averaged for the printed return and length.
RECENT_EPISODE_COUNT: int = 20
# အားသာချက် ပုံမှန်ပြုတဲ့အခါ သုညနဲ့ မစားအောင် ပေါင်းတဲ့ ကိန်း။
# Small number added when normalizing advantages so a zero spread does not divide.
ADVANTAGE_EPSILON: float = 0.00000001
# မွမ်းမံမှု ဘယ်နှစ်ခါတိုင်း checkpoint သိမ်းပြီး အကဲဖြတ်မလဲ။
# Updates between saving the checkpoint and running an evaluation.
SAVE_INTERVAL: int = 10
# မွမ်းမံမှု ဘယ်နှစ်ခါတိုင်း ကြည့်ရှုသူမှာ တစ်ပိုင်း ပြမလဲ။
# Updates between showing one episode in the viewer.
PREVIEW_INTERVAL: int = 50
# အောက်ကနေ မတ်တတ်ရောက်မှု စမ်းသပ်တဲ့ ကြာချိန်၊ စက္ကန့်။
# Seconds for the evaluation that starts with the pole hanging down.
EVALUATION_HANG_SECONDS: float = 12.0
# ယိမ်းနေတဲ့အနေအထားက ကိုင်နိုင်မှု စမ်းသပ်ချိန်၊ စက္ကန့်။
# Seconds for the evaluation that starts from a lean.
EVALUATION_LEAN_SECONDS: float = 8.0
# အဆုံးပိုင်း ဘယ်နှစ်စက္ကန့်ကို မတ်တတ်ကိုင်မှု အချိုးတွက်မလဲ။
# Seconds at the end of an evaluation that count toward the upright fraction.
EVALUATION_TAIL_SECONDS: float = 4.0
# ယိမ်းစမ်းသပ်မှု စတင်ထောင့်၊ ရေဒီယံ။
# Starting pole angle, in radians, for the lean evaluation.
EVALUATION_LEAN_ANGLE: float = 0.35
# အကောင်းဆုံး checkpoint ရွေးတဲ့အခါ ယိမ်းကိုင်အမှတ် အလေးချိန်။
# Weight of the lean-hold score when choosing the best checkpoint.
LEAN_SCORE_WEIGHT: float = 0.35
# အကောင်းဆုံး checkpoint ရွေးတဲ့အခါ အောက်ကနေ မတ်တတ်ရောက်အမှတ် အလေးချိန်။
# Weight of the from-hanging score when choosing the best checkpoint.
HANG_SCORE_WEIGHT: float = 0.65

# ကြည့်ရှုသူ ကင်မရာ အလျားလိုက်လှည့်ထောင့်၊ ဒီဂရီ။
# Viewer camera yaw, in degrees.
CAMERA_AZIMUTH: float = 90.0
# ကင်မရာ မော့ထောင့်၊ ဒီဂရီ။ အနုတ်က အပေါ်ကနေ အောက်ကြည့်တယ်။
# Viewer camera pitch, in degrees. Negative looks down from above.
CAMERA_ELEVATION: float = -8.0
# ကင်မရာနဲ့ မြင်ကွင်းအလယ် အကွာအဝေး။
# Distance from the camera to the look-at point.
CAMERA_DISTANCE: float = 3.6
# ကင်မရာ ကြည့်နေတဲ့ နေရာ၊ x y z။
# Point the camera looks at, as x, y, z.
CAMERA_LOOKAT: tuple[float, float, float] = (0.0, 0.0, 0.7)
# စစ်ဆေးမှု အောင်ဖို့ နောက်ဆုံးအချိန်မှာ မတ်တတ်ရှိရမယ့် အချိုး။
# Fraction of the check's final seconds that must be upright to pass.
CHECK_HOLD_FRACTION: float = 0.75
# စစ်ဆေးမှု အဆုံးထောင့် ဒီဒီဂရီထက် ငယ်မှ အောင်တယ်။
# Final pole angle, in degrees, must be smaller than this to pass the check.
CHECK_FINAL_ANGLE_DEGREES: float = 15.0
# စစ်ဆေးမှု အဆုံးလှည်းတည်နေရာ ဒီမီတာထက် ငယ်မှ အောင်တယ်။
# Final cart position, in meters, must be smaller than this to pass the check.
CHECK_CART_LIMIT: float = 0.5
# ပြတင်းပေါက်မပါ စစ်ဆေးမှုရဲ့ ကျပန်းမျိုးစေ့။
# Random seed for the windowless check.
CHECK_SEED: int = 1
# လေ့ကျင့်နေစဉ် ပြသမှု မျိုးစေ့အခြေ။ မွမ်းမံမှုအမှတ်ကို ဒီအပေါ် ပေါင်းတယ်။
# Seed base for the training preview. The update number is added to this.
PREVIEW_SEED_OFFSET: int = 10_000
# ကြည့်ရှုပြသမှု ကျပန်းမျိုးစေ့။
# Random seed for watch and play.
PLAY_SEED: int = 0
# ကြည့်ရှုတဲ့အခါ ဒီဒီဂရီအတွင်း ဆက်ရှိမှ ကိုင်ထားတယ်လို့ မှတ်တယ်။
# During playback, the pole counts as held while it stays inside this angle, in degrees.
UPRIGHT_HOLD_DEGREES: float = 25.0
# ဒီစက္ကန့် ကိုင်ထားပြီးရင် တိုင်ကို အောက်ပြန်ချတယ်။
# After the pole has been held this many seconds, playback hangs it again.
UPRIGHT_HOLD_SECONDS: float = 10.0
# ကြည့်ရှုသူမှာ အချိန်၊ ထောင့်၊ လှည်း၊ အားကို ပုံနှိပ်တဲ့ အချိန်ကွာဟမှု၊ စက္ကန့်။
# Seconds between printed time, angle, cart, and force lines in the viewer.
LOG_INTERVAL: float = 0.5

# အောက်ကနေ အပေါ်တက်အောင် စွမ်းအင်ဖြည့်တဲ့ အမြှောက်။ swing-up ထိန်းချုပ်မှုမှာ သုံးတယ်။
# Energy-pump gain. Used by the hand-written swing-up controller.
ENERGY_GAIN: float = 18.0
# လှည်းကို အလယ်ပြန်ဆွဲတဲ့ စပရင်အား။ swing-up ထိန်းချုပ်မှုမှာ သုံးတယ်။
# Spring gain that pulls the cart back to the center. Used by swing-up.
CART_POSITION_GAIN: float = 3.0
# လှည်းအမြန်နှုန်းကို လျှော့တဲ့ အား။ swing-up ထိန်းချုပ်မှုမှာ သုံးတယ်။
# Gain that damps cart velocity. Used by swing-up.
CART_VELOCITY_GAIN: float = 2.2
# တိုင် ဒီရေဒီယံအတွင်း ရောက်ပြီး နှေးရင် သင်ယူထားတဲ့ မူဝါဒကို လွှဲတယ်။
# Angle, in radians, inside which a slow pole is handed to the learned policy.
CATCH_ANGLE: float = 0.40
# မူဝါဒကို လွှဲဖို့ တိုင်နှုန်း ဒီထက် ငယ်ရမယ်။
# Pole rate must be below this before swing-up hands over to the learned policy.
CATCH_POLE_RATE: float = 2.5
