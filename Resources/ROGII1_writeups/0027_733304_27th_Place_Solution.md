# 27th Place Solution

Authors: Ryo Takaki | votes 17 | https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/writeups/733304

First, thank you to ROGII for hosting this competition, and to the Kaggle team.

I would also like to thank everyone who openly shared ideas and took part in the discussions. In particular, the many ideas @hengck23 shared early in the competition, @tuckerarrants' ongoing discussions with other participants, @ren4yu's comments on the relationship between CV and LB, and @k256net's discussion of tabular models—even though I ultimately did not use them—all had a strong influence on my strategy.

**Result: 6.651 private (27th) / 5.327 public.**

A complete account of everything I tried would be too long, so I will first give an overview of the solution and then focus on the parts that I think were relatively distinctive.

---

## 1. Overview

I framed the task as a **2D alignment problem**.

For each well, I constructed an image whose **vertical axis represented candidate vertical offsets** (±96 ft in 2 ft increments) and whose **horizontal axis represented position along the well**. The three main channels were:

- the horizontal well's GR;
- the typewell GR sampled at each candidate offset;
- their difference, representing the matching residual.

This gives the network direct access to the question: **“How strongly do the observed GR and the reference GR disagree if the well is located at this candidate depth?”** The network therefore does not need to construct this comparison internally.

The image was processed by a **2D U-Net with a ConvNeXt backbone**, which output a **softmax distribution over offsets for each column**. The final prediction was the **expectation of that distribution (soft-argmax)**, allowing a classification head to produce a continuous value. Predicting a distribution rather than directly regressing a single number was what made most of the downstream processing possible.

The final prediction combined:

- **three CNN lineages**: a ConvNeXt model and a second backbone using attention along the offset axis, both operating on the ±96 ft grid described above, plus a separate lineage with a wider **±192 ft** window for wells with unusually large drift;
- **a particle filter**, using the classical combination of a GR likelihood and a motion model. Its errors were different from those of the CNNs, so blending it in improved robustness;
- posterior-entropy-based weighting of the individual members.

During decoding, I multiplied the CNN posterior by a **prior whose width increased with distance from PS, the last known point**, before taking the expectation. I estimated the shape of this prior from the training data. The farther a point was from PS, the more the true trajectory could plausibly have drifted.

The particle filter incorporates this uncertainty implicitly through its motion model. When decoding a CNN posterior, however, I found it useful to include it explicitly. The resulting trajectory was then smoothed using a piecewise-linear procedure.

---

## 2. The Idea That Helped Most

The idea was to **take the posterior of a model pretrained on simulated geology, multiply it by a distribution derived from the real ground-truth labels that suppressed incorrect peaks, and fine-tune the model against the resulting distribution.**

This was the largest single improvement in my pipeline: **the engine without this step scored 7.931 on the public leaderboard, while the engine with it scored 5.747.**

### Where It Came From

Pretraining was performed on **simulated geology**. For each well, I generated synthetic drift using the well's own trajectory and typewell, borrowed realistic drift shapes from the training wells, and added noise estimated from the GR residuals in the known interval.

When I examined the resulting predictions, the main issue that stood out was **multimodality caused by cycle skipping**. GR patterns are quasi-periodic, so an incorrect depth can sometimes match the observed GR almost as well as the true depth. A false peak then emerges in the posterior and pulls the expected value away from the truth.

When I thought, “I want to erase this false peak,” the natural operation that came to mind was **multiplication**. Multiplying an unwanted region by a small value causes the peak to collapse. On the training data, where the truth is known, I could assign low weight to posterior regions far from the true value.

I developed and implemented this idea while discussing it with Claude.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4206302%2F214954bd1044f13a77f50098d9db4438%2Fwriteup_fig1_product_idea.png?generation=1786016994332946&alt=media)

### What I Want to Say Honestly

Because the method worked so well, I initially believed that it was an original trick.

However, while writing this up and thinking about it more carefully, I realized that **“multiplying a small weight onto the wrong peak” and “multiplying a large weight onto the correct peak” become the same operation after normalization.**

I arrived at the method through the first interpretation, so it felt as though I was doing something unusual. In practice, however, I was doing the second: **placing more weight around the ground truth, which is quite close to ordinary supervised learning.**

Going one step further, I now suspect that **simply pretraining on simulated data and then fine-tuning normally on real data might work equally well, or perhaps even better.**

I believed that the product form itself was essential because I was anchored by an earlier result: **jointly training on simulated and real data had not helped.** From that, I concluded that “training directly on the real labels is a dead end,” and I never tested the simpler sequential alternative:

1. pretrain on simulated data;
2. then fine-tune normally on real data.

A controlled experiment could settle this. However, if I waited until I had run every experiment that occurred to me while writing, I would probably never finish this write-up. I am therefore reporting the method and my current interpretation as they stand.

---

## 3. An Idea That Did Not Work — The Anchor's Relative Position Within Its Geological Unit

This was an example of an idea that looked promising, contained real signal, and still added no value.

**The setup:** the geology segmentation (`Geology`) is available only for the training typewells; the test files contain only `TVT` and `GR`. However, **each well does not necessarily have a unique typewell—many wells reuse the same reference log**, and wherever their TVT ranges overlap, the GR values are exactly identical.

This means that **matching on GR(TVT) identifies which training typewell corresponds to a test typewell, allowing its geology segmentation to be transferred as well.**

As a validation experiment, I hid one complete typewell at a time and matched it against the remaining typewells. For almost every well, this recovered the same reference curve, and the transferred geology segmentation agreed with the original.

This made it possible to calculate, even for the test wells:

- the relative position of PS, the last known point, within its geological unit;
- the remaining distance in feet to the next geological boundary.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F4206302%2F4ea3c19d2ce650ebd4b1fedf5924be2a%2Fwriteup_fig2_within_unit.png?generation=1786017023573469&alt=media)

Geological drift **rarely crosses a geological boundary**. I therefore expected that knowing approximately where PS lay within its unit would help constrain how far the trajectory could drift afterward.

However, adding these quantities as explicit features produced no improvement. The model appeared to have already learned essentially the same behavior without being given the features directly.

---

## 4. Reflections

With modern AI tools, much of the coding can now be delegated to AI. This allows people to spend more time generating ideas and interpreting and analyzing results. I still believe that this is broadly true.

However, easier implementation does not necessarily mean that **running experiments indiscriminately is the right strategy**.

The issue I failed to recognize until the very end—the one described in Section 2—was not something that one additional experiment would necessarily have revealed. I could have noticed it earlier simply by **restating, in plain language, what the method was actually doing**.

In retrospect, I should have used AI not only to write experimental code, but also to write more careful diagnostic and analysis code, while spending more of my own time checking assumptions and inspecting the raw data.

Regarding the final result, I remained within the public gold-medal range for more than a month, but dropped on the private leaderboard and ultimately missed gold.

Still, among more than 300 submissions, I managed to select the submission that achieved my best private score as one of my final submissions. That experience reinforced how important it is to trust cross-validation rather than being pulled around by movements on the public leaderboard.