# ROGII-1 (Geology Prediction) vs ROGII-2 (Curve Tracing): তুলনা ও ধার করা জ্ঞান

তারিখ: ২০২৬-১১-২১। চিহ্ন: (V) = যাচাই করা, ফাইল বা API থেকে দেখা। (I) = অনুমান।

## ১. এক নজরে পার্থক্য

| বিষয় | ROGII-1: Wellbore Geology Prediction | ROGII-2: Wellbore Curve Tracing |
|---|---|---|
| ধরন / পুরস্কার | Featured, $50,000, ৬,১২৫ টিম, শেষ ২০২৬-০৮-০৫ (V) | Community, $10,001, ~৫৮ টিম, শেষ ২০২৬-১২-২০ (V) |
| সমস্যার ধরন | Tabular / 1-D সিকোয়েন্স রিগ্রেশন (geosteering) (V) | Computer vision: স্ক্যান করা ছবি থেকে কার্ভ বের করা (instance segmentation / tracing) (V) |
| ইনপুট | horizontal well CSV (MD, X, Y, Z, GR, TVT_input) আর typewell CSV (TVT, GR, Geology) (V) | স্ক্যান করা well-log TIFF (RGBA), চওড়া ~১.১–১.৭k px, লম্বা ১ লাখ px-এর বেশি (V) |
| আউটপুট | প্রতি ১ ft MD-তে একটা TVT সংখ্যা, PS পয়েন্টের পরে (V) | প্রতিটা কার্ভের polyline `[x,y]`, গ্যাপ হলে `null`, প্রতি well-এ সর্বোচ্চ ৩০০টা কার্ভ (V) |
| লেবেল | ম্যানুয়ালি ইন্টারপ্রেট করা TVT আর formation tops (V) | annotated polyline আর 0/1 mask, লেবেল সম্পূর্ণ শুধু `zone`-এর ভেতরে (V) |
| মেট্রিক | সব পয়েন্ট একসাথে ধরে dTVT-এর RMSE, কম হলে ভালো (V) | Curve-PQ: τ = ৪ px, Hungarian matching (F ≥ ০.৫), ১৬০০ সারির উইন্ডোতে গোনা, বেশি হলে ভালো (V) |
| মূল চ্যালেঞ্জ | GR সিগন্যাল typewell-এর সাথে align করা, dip অনুমান করা (V) | কার্ভ টুকরো হয়ে যাওয়া (fragmentation) আর কয়েকটা কার্ভ জুড়ে যাওয়া (merging); আলাদা কার্ভের identity ঠিক রাখা (V, AGENTS.md) |
| ছবির ভূমিকা | train PNG শুধু ভিজুয়ালাইজেশনের প্লট, মডেলের ইনপুট নয় (V) | ছবিই একমাত্র ইনপুট (V) |
| টপ স্কোর | ১ম প্রাইভেট RMSE ≈ ৫.৬৪ (I, 192nd-place blog থেকে) | পাবলিক LB-র ১ নম্বর ০.৮৯৪২, বেসলাইন ~০.৪২ (V, ২০২৬-১১-২১) |
| লিক বা ঝুঁকি | পাবলিক টেস্টের well-গুলো train-এও ছিল, তাই পাবলিক LB ফোলানো, CV আর LB মেলেনি (V) | পরীক্ষার 1,000 well, 30/70 split; LB probing নিষিদ্ধ (V) |

**সারকথা:** দুটো প্রতিযোগিতার ডোমেইন একই, অর্থাৎ well log, gamma ray আর তেল-গ্যাস geosteering। কিন্তু মেশিন লার্নিংয়ের দিক থেকে কাজ দুটো সম্পূর্ণ আলাদা।
- ROGII-1: সংখ্যার সিকোয়েন্স থেকে গভীরতা অনুমান করা।
- ROGII-2: কাগজে ছাপা লগ ডিজিটাইজ করা, অর্থাৎ ছবি থেকে লাইন বের করা।

ROGII-1-এর কোড বা মডেল সরাসরি ROGII-2-তে কাজে আসবে না। ধার করা যাবে **domain জ্ঞান আর কিছু ধারণাগত কৌশল**।

## ২. ROGII-1 থেকে কী কী ধার করা যায়

### ক) Domain জ্ঞান: বেশি কাজের (I, ROGII-1-এর slide আর ডেটা থেকে অনুমান)
1. **Well log কী দেখায়।** গভীরতা চলে উপর থেকে নিচে (y অক্ষ), আর track-এ থাকে GR, resistivity ইত্যাদি কার্ভ।
   - ROGII-2-এর ছবিগুলো ঠিক এরকম লগেরই স্ক্যান: একাধিক track, প্রতিটা track-এ কয়েকটা কার্ভ, পেছনে grid।
   - তাই কার্ভগুলো মোটামুটি **depth-monotonic**: প্রতি সারিতে প্রতিটা কার্ভের একটাই x মান থাকে।
   - এটা একটা শক্তিশালী prior। কার্ভ linking-এ "প্রতি y-তে একটা x" constraint দেওয়া যায়।
2. **GR কার্ভ কেমন দেখতে।** GR সাধারণত ০ থেকে ১৫০ API স্কেলে আঁকা হয়।
   - কার্ভ track-এর সীমা ছাড়িয়ে গেলে **wrap-around বা backup curve** দেখা যায়, যা কার্ভ লাফ দেওয়ার মতো দেখায়।
   - linking-এ এটা আলাদা করে সামলাতে হবে।
3. **একই ছবিতে কয়েক রকম কার্ভ।** GR, caliper, resistivity (প্রায়ই log scale-এ), density, neutron একসাথে থাকে।
   - এদের লাইনের ধরন (solid, dashed, dotted) আর রং আলাদা।
   - তাই রং আর লাইন-স্টাইল দিয়ে কার্ভ আলাদা করা যায়, যেটা AGENTS.md-ও বলছে।
4. **গভীরতার স্কেল।** ১ ft-এর সমান সারির ধাপ, depth header আর depth track দেখে zone আর track বোঝা যায়।

### খ) পদ্ধতিগত কৌশল: ধারণা হিসেবে
| ROGII-1-এর কৌশল | ROGII-2-তে যেভাবে কাজে লাগবে |
|---|---|
| **Particle filter বা DTW দিয়ে TVT ধাপে ধাপে track করা** (টপ পাবলিক নোটবুকের মূল কৌশল) | **কার্ভ tracing-কেও sequential tracking হিসেবে দেখা যায়।** উপর থেকে নিচে প্রতি সারিতে প্রতিটা কার্ভের x অবস্থান track করা যায় Kalman, particle filter, Viterbi বা DP দিয়ে। খরচ হবে segmentation probability, রঙের মিল আর মসৃণতা থেকে। junction আর merging সমস্যার জন্য এটাই সবচেয়ে প্রাসঙ্গিক ধার। |
| **দুটো সম্ভাব্য উত্তর থাকলে দুদিকেই বাজি রাখা (bimodal hedge)** | কার্ভ ক্রস করার জায়গায় দুটো সম্ভাব্য পথ থাকে। তখন কম খরচের পথ বেছে নেওয়া যায়, অথবা নিশ্চিত না হলে সেখানে কার্ভ কেটে দেওয়া যায়। |
| **Prefix calibration** (দৃশ্যমান অংশে ফিট করে বাকিটায় প্রয়োগ) | প্রতি well-এ বা প্রতি track-এ রং আর মোটা-চিকনের মতো বৈশিষ্ট্য self-calibrate করা: প্রথমে নিশ্চিত অংশগুলো থেকে কার্ভের রঙের প্রোফাইল শিখে নিয়ে অনিশ্চিত অংশে কাজে লাগানো। |
| **নিজে যাচাই করে তবেই সংশোধন (self-verifying)**: সংশোধন করলে prefix-এর ভুল কমলে তবেই সেটা রাখা | post-processing-এর প্রতিটা নিয়ম (merge, split, gap-bridge) local metric দিয়ে যাচাই করে তবেই রাখা। |
| **কয়েকটা আলাদা পাইপলাইনের blend, hill-climbing দিয়ে weight ঠিক করা** | segmentation model-এর ensemble বা TTA। কয়েকটা linking কৌশল চালিয়ে প্রতি উইন্ডোতে সেরাটা বেছে নেওয়া। |
| **CV আর LB না মেলার শিক্ষা** (লিক আর overfitting) | **well ধরে আলাদা করা validation রাখতে হবে** (b12 এবং কয়েকটা ব্যাচ)। পাবলিক LB মাত্র ৩০%, তার পেছনে ছুটে বেশি টিউন করা যাবে না। |

### গ) যা ধার করা যাবে না
- GR আর typewell alignment-এর কোড, TVT, formation tops, LightGBM বা XGB-এর tabular feature: ইনপুট সম্পূর্ণ আলাদা।
- ROGII-1-এর PNG দিয়ে ছবির pretraining: ওগুলো matplotlib দিয়ে আঁকা পরিষ্কার প্লট, স্ক্যান নয় (V)। (I) তবে **কৃত্রিম ট্রেনিং ডেটা বানানোর আইডিয়া** এখান থেকেই আসে।
  - ROGII-1-এর CSV-তে আসল GR log আছে। সেগুলো স্ক্যান-স্টাইলে render করা যায়, সাথে grid, কাগজের রং আর noise।
  - তারপর পিক্সেল-নিখুঁত লেবেলসহ synthetic well-log ছবি বানিয়ে pretraining করা যায়।
  - **শর্ত:** Rules-এ external data অনুমোদিত কি না এবং ROGII-1-এর ডেটার লাইসেন্স দেখে নিতে হবে। এখনো যাচাই করা হয়নি।

## ৩. ROGII-2-এর metric থেকে কৌশলগত শিক্ষা (V, metric.py থেকে)
- ৫০ px-এর চেয়ে ছোট টুকরো বাদ পড়ে, তাই ছোট টুকরো আউটপুট দেওয়ার কোনো লাভ নেই।
- স্কোর গোনা হয় ১৬০০ সারির উইন্ডোতে আলাদাভাবে। তাই উইন্ডোর ভেতরে কার্ভ অবিচ্ছিন্ন রাখা আর identity ঠিক রাখাই আসল। উইন্ডো পেরিয়ে linking-এর গুরুত্ব কম।
- spurious আর missed দুটোরই খরচ ০.৫। একই কার্ভের উপর দুটো প্রেডিকশন দিলে একটা spurious গোনা হয়, তাই **duplicate সরাতে হবে**।
- zone-এর বাইরের প্রেডিকশন বিনামূল্যে, তবে test-এ zone দেওয়া নেই। (I) তাই zone বা track detection-ও শিখতে হবে, অথবা পুরো ছবিতে প্রেডিক্ট করতে হবে, কারণ zone-এর বাইরে কোনো শাস্তি নেই।
- উইন্ডোর স্কোর ওজন ছাড়া গড় করা হয়, তাই ছোট শেষ-উইন্ডোর গুরুত্ব পূর্ণ উইন্ডোর সমান।

## ৪. ROGII-1-এর top-10 রাইটআপ থেকে শিক্ষা (V, writeup পড়ে)
বিস্তারিত: `ROGII1_writeups_summary.md`। মূল রাইটআপ আছে `ROGII1_writeups/`-এ।

1. **2D path decoding (সবচেয়ে বড় মিল):** ১ম, ২য়, ৯ম আর ২৬তম স্থান TVT×MD-কে একটা 2D ছবি হিসেবে দেখেছে। U-Net প্রতি কলামে কোন সারিতে পথ আছে তার সম্ভাবনা দেয়, তারপর DP, soft-argmax বা forward DP দিয়ে পথ বের করা হয়।
   - ROGII-2-তে এটা হুবহু খাটে: একটা track-এর ভেতরে প্রতিটা কার্ভ হলো "প্রতি y-তে একটা x" পথ।
   - (I) Curve-PQ-তে দুটো কার্ভের গড় নেওয়া ভুল, তাই সেখানে expectation-এর বদলে Viterbi বা best-path decoding দরকার।
2. **Synthetic data সবচেয়ে কার্যকর lever ছিল** (৪র্থ, ৫ম, ৮ম, ২৬তম স্থান):
   - ৮ম: fine-tune করার সময়ও ৫০% synthetic রেখে দেওয়া ভালো কাজ করেছে।
   - ২৬তম: synthetic ডেটার জ্যামিতি আসলের চেয়ে কঠিন হওয়া উচিত।
   - real-vs-synthetic classifier দিয়ে অবাস্তব generator ধরা হয়েছে।
   - **ROGII-2-তে:** track, grid, রঙিন কার্ভ (solid, dashed, dotted), crossing, wrap আর scan noise render করে নিখুঁত instance লেবেলসহ ছবি বানানো। আসল mask অসম্পূর্ণ, synthetic তাতে নেই।
3. **Refinement:**
   - stacked U-Net নিজের আগের অনুমান আবার ইনপুট হিসেবে নেয় (২৬তম)। RAFT-এর মতো iterative refiner (২০তম)।
   - ৭ম: আসল OOF প্রেডিকশনের উপর ট্রেন করা refiner শুধু ইনপুট কপি করে। synthetic ভুল দিয়ে pretrain করলে কাজ করে। আমাদের ক্ষেত্রে সেই ভুল হবে crossing-এ কার্ভ বদলে যাওয়া আর ভাঙন।
4. **Candidate diversity:**
   - ৬ষ্ঠ: আলাদা আলাদা ধরনে ভুল করা ৯১টা candidate একসাথে কাজে লেগেছে।
   - ৮ম: প্রতি উইন্ডোতে সেরা candidate বাছার oracle headroom অনেক বড়, যা Curve-PQ-এর উইন্ডোর সাথে মেলে।
   - তবে বড় reranker overfit করেছে (২য়, ১০ম)। equal-weight ensemble আর seed averaging ভালো কাজ করেছে।
5. **CV discipline:** পাবলিক LB আর প্রাইভেটের correlation ছিল নেতিবাচক বা শূন্যের কাছে। প্রায় সব top দল final সাবমিশন বেছেছে grouped CV দেখে।

## ৫. অফিসিয়াল ROGII-2 বেসলাইনের দুর্বলতা (V, বিস্তারিত: `ROGII2_public_notebooks/baseline_summary.md`)
- শুধু b01-এর ৫০০টা well-এ ট্রেন করা। ছোট U-Net, প্রায় ১.৫৬M প্যারামিটার, pretrained encoder নেই। BCE+Dice loss, ১৪ epoch।
- **skeleton-এর প্রতিটা connected component থেকে একটা কার্ভ বানানো হয়, তাই crossing-এ কার্ভ জুড়ে যায় (merge)।** linking greedy আর শুধু endpoint দেখে করা হয়।
- zone, grid, tile seam আর TTA কোনোটাই ব্যবহার করা হয়নি। ১০০ px-এর minimum দৈর্ঘ্যও metric দেখে টিউন করা নয়।
- **পরামর্শিত দিক:** তিনটা জিনিস আউটপুট করা: heatmap, দিক (direction) আর রং/স্টাইলের embedding। সাথে DP বা Viterbi tracker, synthetic pretraining, আর local Curve-PQ harness যা ভুলগুলোকে merge, split, miss আর spurious-এ ভাগ করে দেখায়।

## ৬. ROGII-2 Rules (V, `competition_files/competition_pages.md`)
- external data আর model চলবে, যদি সবার জন্য সমানভাবে পাওয়া যায় বা Reasonableness Standard মানে। ডেটা ব্যবহার করা যাবে শুধু প্রতিযোগিতা আর অবাণিজ্যিক গবেষণার জন্য।
- দিনে ৫টা সাবমিশন, final ২টা, টিমে সর্বোচ্চ ৫ জন। CSV বা zip আপলোড করে সাবমিট করতে হয়, code competition নয়।
- ট্রেনে ৫,৯১৩টা well, ১২টা ব্যাচে। টেস্টে ১,০০০টা।
- পুরস্কার: ১ম $3,001, ২য় থেকে ৮ম $1,000 করে। জিতলে পুরোপুরি reproducible কোড আয়োজকদের দিতে হবে।

## ৭. যা এখনো বাকি
- ROGII-2-এর discussion: search-এ মাত্র ২টা টপিক পাওয়া গেছে ("Strange trace examples" আর একটা loading সমস্যা)।
- আয়োজকের ১-GPU বেসলাইনটা পাওয়া যায়নি, ২-GPU-টা পাওয়া গেছে।

## সূত্র
- ROGII-1 task .pptx, CSV আর PNG (Kaggle API দিয়ে নামানো), টপ পাবলিক নোটবুক (evgendvorkin 7.872, daniilkrasnovvv 6.390, cdeotte xgb-starter, pilkwang EDA)।
- 192nd-place blog: https://zenn.dev/fusic/articles/240bd206835c53
- ROGII-1 writeups (kagglesdk search API), ROGII-2 competition pages (list_competition_pages)
- ROGII-2: `competition_files/AGENTS.md`, `metric.py`, লিডারবোর্ড (API)।
