

# PAGE: data-description

The data are scans of **well logs** with hand-traced curves. Each *well* is one image; ids are 8-character hashes.

## Files

| Path | What it is |
|---|---|
| `train_images_b01 … b12/<id>.tif` | training scans, 12 batches (5,913 wells in total) |
| `train_masks_b01 … b12/<id>.png` | binary mask of the annotated curves for each training scan (1 = a curve passes here) |
| `train_curves_b01 … b12.csv` | the annotated curves of every training well: `id, curves, zone` |
| `train_manifest.csv` | `id, part`: the batch (`b01 … b12`) of every training well |
| `test_images_01/`, `test_images_02/` | 1,000 test scans (500 + 500); the curves are hidden |
| `sample_submission.csv` | the submission format: `id, curves` (all wells, empty predictions) |
| `metric.py` | the competition metric (a single file with a compiled kernel inside; falls back to pure Python) |
| `metric_native.rs` | the source of the compiled kernel, for the curious |

(Kaggle unpacks every archive into a folder with the name of the archive.)

## Images

* TIFF, RGBA (convert to RGB), roughly 1,100 to 1,700 px wide and up to **more than 100,000 px tall**. One well is a long
  narrow strip; most wells are tens of thousands of rows.
* The scans come from different sources: different paper, printing, colour, grid, number of tracks and curve styles.
* The scans were cleaned before release: scan headers and inserts were removed and company names and similar marks were blanked out.
  Some printed text (curve names, depth, scale labels, descriptions) remains, as do inserted photographs of rock samples.

## Annotation

* **`curves`** is a JSON list of curves. A curve is a list of `[x, y]` points in image pixels (`x` = column, `y` = row).
  A `null` inside a curve marks a gap (the annotator stopped; the line is not continuous there). Polylines are simplified, so
  the points are not one per row.
* **`zone`** is a JSON list of rectangles `[x0, y0, x1, y1]`: the tracks in which the annotator traced at least one curve, limited
  to the annotated depth range. **The annotation is complete only inside the zone, and only the zone is scored.**
  Curves outside the zone exist in the images but were not annotated, so do not expect labels there.
* **`train_masks_*`** are the same annotation drawn as a binary image, convenient for segmentation.
* **Not every curve in the zone is guaranteed to be annotated.** Annotators traced the curves they needed. That is part of the
  task: the metric is built so that it does not punish curves in the places nobody annotated.

## Test set and leaderboards

* The test scans are 1,000 wells; **30 % (300 wells) form the public leaderboard and 70 % (700 wells) the private one**.
  Which well belongs to which is not disclosed.
* Training and test wells are different wells. The split was made by groups of related scans, so near-duplicates of a test scan
  are not in the training set.

## Size

About **112 GB** in total (the images are the bulk); the masks and the csv files are about 9 GB together.
Kaggle notebooks mount the competition data without copying; if you work locally, download a few batches first
(`kaggle competitions download -c rogii-2-wellbore-curve-tracing -f <file>`).

## Use the data in Kaggle notebooks

Notebooks (Code tab) are not enabled for this competition, so the competition data cannot be attached to a notebook directly. The same files are published as two Kaggle Datasets (same layout, same licence: non-commercial use only). In a notebook use **Add Input -> Datasets** and add both:

* [ROGII wellbore curves: train](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-train): `train_images_b01 ... b12`, `train_masks_b01 ... b12`, `train_curves_b01 ... b12.csv`, `train_manifest.csv`
* [ROGII wellbore curves: test and tools](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-test): `test_images_01`, `test_images_02`, `sample_submission.csv`, `metric.py`, `metric_native.rs`, `AGENTS.md`

They contain no test annotation. Submissions are ordinary CSV/zip uploads from the Submit page (or the `kaggle competitions submit` command).

## Data use

The data may be used for **non-commercial purposes only**: participation in the competition and on the Kaggle forums, and academic research and education. Please do not re-upload or redistribute the data elsewhere: the official public copies are the Kaggle Datasets listed above.


# PAGE: Description

Imagine a well log as a very long, very narrow chart. On a typical scan it is about 1,500 pixels wide and can be more than 100,000 pixels tall. It has several tracks side by side, a printed grid, depth marks and text labels, and in each track a few curves: solid, dashed or dotted, in different colours, crossing each other and sometimes running off the track and coming back. Rock-sample photographs, lithology patterns and colour fills are printed between the tracks.

This is the form in which most historic logs exist. Before they can be searched, compared and fed into models, every curve has to be turned back into a list of points. Operators do it by clicking along every line, and a long well means a lot of clicking.

In this competition you build a model that does it automatically. For every scanned log you return the **traced curves as polylines**, and the result is compared with curves drawn by professional annotators.

What makes it interesting:

* **The curves are thin, many and overlapping.** A log has several tracks, each with several curves of different colours and
  styles (solid, dashed, dotted), over a printed grid, with text labels, fills and lithology patterns.
* **It is not segmentation.** The result has to be *separate curves*. One curve broken into pieces, or two curves merged into
  one, costs points even when every pixel is right.
* **The annotation is incomplete on purpose.** Annotators traced the curves they needed; other real curves on the same scan were
  left alone. The metric only looks inside the *evaluation zone* (the tracks in which the annotators worked), so the model is not
  punished for curves nobody annotated, and it is punished for inventing curves where annotators did work.
* **Scale.** A single well is a very long, narrow image; a good solution reads it in windows and stitches the result.

A solution that works makes digitising legacy logs faster and cheaper, and the curves it returns can be checked and corrected
instead of drawn from scratch.

## Getting started

* **Baseline** ([notebook](https://www.kaggle.com/code/asimandia/rogii-baseline-unet-2gpu-local)): data -> training crops -> U-Net -> skeleton and curve linking -> local score -> `submission.csv.zip`. It trains on one batch and scores about **0.44 on our local validation** (60 wells of batch 12); a full run takes about 6 hours on Kaggle "GPU T4 x2". Everything is plain code meant to be read and improved.
* **Data in Kaggle notebooks.** Notebooks (Code tab) are not enabled for this competition, so the competition data cannot be attached to a notebook directly. The same files are public Kaggle Datasets (non-commercial use only): [train](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-train) and [test and tools](https://www.kaggle.com/datasets/asimandia/rogii-wellbore-test). Add both with **Add Input -> Datasets**; the baseline notebook does exactly that. Submissions are normal file uploads on the Submit page.
* A local validation recipe: `train_curves_b12.csv` has the same columns as the hidden solution (`id, curves, zone`), so batch 12 is a ready validation set. Score it with `metric.py`:

```python
import metric                      # metric.py from the competition files
sol = pd.read_csv("train_curves_b12.csv", dtype={"id": str}); sol["Usage"] = "Public"
print(metric.score(sol, my_submission_df, "id"))      # windows of 1600 rows; n_jobs=0 uses all cores
```

## Data use

The competition data are for **non-commercial use only** (participation in the competition and on the Kaggle forums, academic research and education).


# PAGE: Evaluation

Submissions are evaluated with **Curve-PQ** (a panoptic-quality style score for curves).

It is computed for each well and averaged.

**Per well**

1. Predicted and annotated curves are resampled every 1 pixel along their polylines and clipped to the well's **evaluation zone**
   (a list of rectangles). Everything outside the zone is ignored. Pieces shorter than 50 px inside the zone are dropped.
2. For a predicted curve *p* and an annotated curve *g*:
   `precision` = share of *p* within **4 px** of *g*, `recall` = share of *g* within **4 px** of *p*,
   `F(p, g) = 2 * precision * recall / (precision + recall)`.
3. Curves are matched **one to one** so that the sum of F is maximal (Hungarian algorithm). A pair counts only if `F >= 0.5`.
4. `S = sum(F over counted pairs) / (pairs + 0.5 * missed + 0.5 * spurious)`, where *missed* are annotated curves without a pair
   and *spurious* are predicted curves inside the zone without a pair.

**Windows.** A well is very long, so the score is computed in **windows of 1600 rows** (aligned to multiples of 1600). Curves are
cut to each window and matched inside it, a well scores the mean over its windows that contain at least one annotated curve,
and the final score is the mean over wells. Because matching is local, a curve you return as several consecutive pieces still
scores in every window it crosses; what matters is that inside each window one predicted curve follows one annotated curve.

Details that matter:

* Wells without any annotated curve inside the zone are not scored.
* A well missing from the submission counts as an empty prediction (score 0 for that well).
* Predicted curves outside the evaluation zone are ignored; they are neither rewarded nor punished.
* The **public leaderboard uses 30 %** of the test wells, the **private leaderboard 70 %**.
* The metric code is published: `metric.py` (and the source of its native kernel, `metric_native.rs`) in the competition files.
  A full run over the test set takes under a minute on a Kaggle machine.

## Submission file

One row per well. `curves` is a JSON list of curves; a curve is a list of `[x, y]` points in **source-image pixels** (`x` = column,
`y` = row). A `null` inside a curve marks a gap: the points before and after it are not joined, e.g.
`[[10,0],[12,50],null,[15,400],[14,450]]`. A well may be left empty (`[]`).

```
id,curves
003bf3a0,"[[[293,252],[307,255],null,[310,253],[319,254]],[[120,300],[121,420]]]"
006edb3a,[]
```

Limits (a submission that breaks them is rejected with an explanation): at most 300 curves per well, at most 5 million points per
well, coordinates up to 1,000,000, a single curve up to 2,000,000 px long, ids only from `sample_submission.csv`.

The files are big (hundreds of MB). Two things keep them manageable:

* write **whole numbers** (`[12,34]`, not `[12.0,34.0]`);
* upload the csv **zipped** (`submission.csv.zip`, a zip with one csv inside); Kaggle accepts it and it is about 3.5 times smaller.

```python
import json, zipfile, pandas as pd

# curves_by_id: {well_id: [[[x, y], [x, y], None, [x, y], ...], ...]}   (ints; None = a gap)
sample = pd.read_csv("sample_submission.csv", dtype={"id": str})
sub = pd.DataFrame({"id": sample["id"],
                    "curves": [json.dumps(curves_by_id.get(i, []), separators=(",", ":")) for i in sample["id"]]})
with zipfile.ZipFile("submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("submission.csv", sub.to_csv(index=False))
```


# PAGE: rules

## ENTRY IN THIS COMPETITION CONSTITUTES YOUR ACCEPTANCE OF THESE OFFICIAL COMPETITION RULES.

### A. LEGALLY BINDING AGREEMENT

The Competition named below is a skills-based competition to promote and further the field of data science. You must register via the Competition website (“**Competition Website**”) to enter. To enter the Competition, you must agree to these Official Competition Rules, which incorporate by reference the provisions and content of the Competition Website and any Specific Competition Rules herein (collectively, the "**Rules**"). Please read these Rules carefully before entry to ensure you understand and agree. You further agree that Submission (as defined below) in the Competition constitutes agreement to these Rules. You may not submit to the Competition and are not eligible to receive the prizes associated with this Competition unless you agree to these Rules. These Rules form a binding legal agreement between you and the Competition Sponsor with respect to the Competition. Your competition Submissions  must conform to the requirements stated on the Competition Website. Your Submissions will be scored based on the evaluation metric described on the Competition Website. Subject to compliance with the Competition Rules, Prizes, if any, will be awarded to Participants (as defined below) with the best scores, based on the merits of the data science models submitted.

**You cannot sign up to Kaggle.com from multiple accounts and therefore you cannot enter or submit from multiple accounts.**

Unless otherwise stated in the Competition-Specific Rules below or prohibited by internal policies of the Competition Entities, employees, interns, contractors, officers and directors of Competition Entities may enter and participate in the Competition, but are not eligible to win any Prizes. "**Competition Entities**" means the Competition Sponsor, Kaggle Inc. (“**Kaggle**”), and their respective parent companies, subsidiaries and affiliates. If you are such a Participant from a Competition Entity, you are subject to all applicable internal policies of your employer with respect to your participation.

### B. COMPETITION-SPECIFIC TERMS AND RULES

**COMPETITION TITLE:** ROGII Wellbore curves recognition

**COMPETITION SPONSOR:** ROGII

**COMPETITION SPONSOR ADDRESS:** 11750 Katy Freeway, Suite 780, Houston, Texas, 77079

**COMPETITION WEBSITE:** https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing

**TOTAL PRIZES AVAILABLE:** $10,001

**First Prize:** $3,001

**Second Prize:** $1,000

**Third Prize:** $1,000

**Fourth to Eighth Prize:** $1,000 each (places 2 to 8 receive $1,000 each; eight prizes in total).

**WINNER LICENSE TYPE:** Non-Exclusive

**DATA ACCESS AND USE:** Competition Use and Non-Commercial & Academic Research

In addition to the provisions of the General Competition Rules below, you understand and agree to the Competition-Specific Rules required by the Competition Sponsor as set forth below:

#### 1. TEAM LIMITS

a. The maximum Team (as defined below) size is five (5).

b. Team mergers are allowed and can be performed by the Team leader. In order to merge, the combined Team must have a total Submission count less than or equal to the maximum allowed as of the Team Merger Deadline (as described below). The maximum allowed is the number of Submissions per day multiplied by the number of days the competition has been running.

#### 2. SUBMISSION LIMITS

a. You may submit a maximum of five (5) Submissions per day.

b. You may select up to two (2) Final Submissions (as defined below) for judging.

#### 3. COMPETITION TIMELINE

Competition Timeline dates (including Entry Deadline, Final Submission Deadline, Start Date, and Team Merger Deadline, as applicable) are set forth on the Competition’s Overview > Timeline page.

#### 4. COMPETITION DATA

a. Data Access and Use. You may access and use the Competition Data for non-commercial purposes only, including participation in the Competition and on Kaggle.com forums, and for academic research and education. The Competition Sponsor reserves the right to disqualify any Participant who uses the Competition Data other than as permitted by the Competition Website and these Rules.

b. **Data Security**. You agree to use reasonable and suitable measures to prevent persons who have not formally agreed to these Rules from gaining access to the Competition Data. You agree not to transmit, duplicate, publish, redistribute or otherwise provide or make available the Competition Data to any party not participating in the Competition. You agree to notify Kaggle immediately upon learning of any possible unauthorized transmission of or unauthorized access to the Competition Data and agree to work with Kaggle to rectify any unauthorized transmission or access.

#### 5. WINNERS’ LICENSE

a. In furtherance of Section C(6) below, you hereby grant and will grant the Competition Sponsor the following license(s) with respect to your Submission if you are a Competition winner:

You hereby grant and will grant to Competition Sponsor and its designees a worldwide, non-exclusive, sub-licensable, transferable, fully paid-up, royalty-free, perpetual, irrevocable right to use, reproduce, distribute, create derivative works of, publicly perform, publicly display, digitally perform, make, have made, sell, offer for sale and import your winning Submission and the source code used to generate the Submission, in any media now known or developed in the future, for any purpose whatsoever, commercial or otherwise, without further approval by or payment to you.


b. For generally commercially available software that you used to generate your Submission that is not owned by you, but that can be procured by the Competition Sponsor at a cost that does not exceed the amount of a prize in the competition, you do not need to grant the license in the preceding Section for that software.

c. You may be required by the Sponsor to provide a detailed description of how the winning Submission was generated, to the Competition Sponsor’s specifications, as outlined in Section B(7) (*Winners’ Obligations*). This may include a detailed description of methodology, where one must be able to reproduce the approach by reading the description, and includes a detailed explanation of the architecture, preprocessing, loss function, training details, hyper-parameters, etc. The description should also include a link to a code repository with complete and detailed instructions so that the results obtained can be reproduced. The repository may be private and shared with the Competition Sponsor only.

#### 6. EXTERNAL DATA AND TOOLS

a. Subject to Subsection (b) below, you may use data other than the Competition Data (“**External Data**”) to develop and test your Submissions. However, you will ensure the External Data is either publicly available and equally accessible to use by all Participants of the Competition for purposes of the competition at no cost to the other Participants, or satisfies the Reasonableness Standard as described in Subsection (b) below. The ability to use External Data under this Section does not limit your other obligations under these Competition Rules, including but not limited to Section B(7) (*Winners’ Obligations*).

b. The use of External Data and models is acceptable unless specifically prohibited by the Competition Host. Because of the potential costs or restrictions (e.g., territorial restrictions or “geo restrictions”) associated with obtaining rights to use External Data or certain software and associated tools, their use must meet the Reasonableness Standard as described below. Also, regardless of the cost challenges as they might affect all Participants during the course of the competition, the costs of potentially procuring a license for software used to generate a Submission, must also be considered. The Competition Host will employ an assessment of whether or not the following criteria can exclude the use of the particular LLM, dataset(s), or tool(s):

i. Are Participants being excluded from a competition because of the "excessive" costs for access to certain LLMs, external data, or tools that might be used by other Participants. The Competition Host will assess the excessive cost concern by applying a “reasonableness” standard (the “**Reasonableness Standard**”). The Reasonableness Standard will be determined by the Competition Host in consultation with Kaggle and applied by the Competition Host in light of certain criteria, including but not limited to, cost thresholds and accessibility. By way of example only, purchasing a license to use a proprietary dataset that exceeds the cost of a prize in the competition may not be considered reasonable.

c. Automated Machine Learning Tools

i. Individual Participants and Teams may use automated machine learning tool(s) (“**AMLT**”) (e.g., Google AutoML, H2O Driverless AI, etc.) to create a Submission, provided that the Participant or Team ensures that they have an appropriate license to the AMLT such that they are able to comply with the Competition Rules.

#### 7. WINNERS’ OBLIGATIONS

a. As a condition to being awarded a Prize, a Prize winner must fulfill the following obligations:

i. Deliver to the Competition Sponsor the final model's software code as used to generate the winning Submission and associated documentation. The delivered software code should follow [these documentation guidelines](https://www.kaggle.com/WinningModelDocumentationGuidelines), must be capable of generating the winning Submission, and contain a description of resources required to build and/or run the executable code successfully. For avoidance of doubt, delivered software code should include training code, inference code, and a description of the required computational environment.

ii. To the extent that the final model’s software code includes generally commercially available software that is not owned by you, but that can be procured by the Competition Sponsor at a cost that does not exceed the amount of a prize in the competition, then instead of delivering the code for that software to the Competition Sponsor, you must identify that software, method for procuring it, and any parameters or other information necessary to replicate the winning Submission; Individual Participants and Teams who create a Submission using an AMLT may win a Prize. However, for clarity, the potential winner’s Submission must still meet the requirements of these Rules, including but not limited to Section B(5) (*Winners’ License*), Section B(7) (*Winners’ Obligations*), and Section C(14) (*Warranty, Indemnity, and Release*).

iii. Individual Participants and Teams who create a Submission using an AMLT may win a Prize. However, for clarity, the potential winner’s Submission must still meet the requirements of these Rules.

iv. The delivered software code and documentation must allow the Competition Sponsor to **reproduce the winning Submission completely**: from the Competition Data and any permitted External Data, through every data preparation, training, inference and post-processing step, including random seeds and a description of the required computing environment. The Competition Sponsor may re-run the code. The code and the description are delivered to the Competition Sponsor only: Prize winners are not required to publish their code or their solution description publicly.

b. Grant to the Competition Sponsor the license to the winning Submission stated in the Competition Specific Rules above, and represent that you have the unrestricted right to grant that license;

c. Sign and return all Prize acceptance documents as may be required by Competition Sponsor or Kaggle, including without limitation: (a) eligibility certifications; (b) licenses, releases and other agreements required under the Rules; and (c) U.S. tax forms (such as IRS Form W-9 if U.S. resident, IRS Form W-8BEN if foreign resident, or future equivalents).

#### 8. GOVERNING LAW

Unless otherwise provided in the Competition Specific Rules above, all claims arising out of or relating to these Rules will be governed by California law, excluding its conflict of laws rules, and will be litigated exclusively in the Federal or State courts of Santa Clara County, California, USA. The parties consent to personal jurisdiction in those courts. If any provision of these Rules is held to be invalid or unenforceable, all remaining provisions of the Rules will remain in full force and effect.

### C. GENERAL COMPETITION RULES

#### 1. ELIGIBILITY

a. To be eligible to enter the Competition, you must be (i) a registered account holder at Kaggle.com; (ii) the older of 18 years old or the age of majority in your jurisdiction of residence (unless otherwise agreed to by Competition Sponsor and appropriate parental/guardian consents have been obtained by Competition Sponsor); (iii) not a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, or North Korea; and (iv) not a person or representative of an entity under U.S. export controls or sanctions (see [https://ofac.treasury.gov/](https://ofac.treasury.gov/)).

b. Competitions are open to residents of the United States and worldwide, except that if you are a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, North Korea, or are subject to U.S. export controls or sanctions, you may not enter the Competition. Other local rules and regulations may apply to you, so please check your local laws to ensure that you are eligible to participate in skills-based competitions. The Competition Host reserves the right to forego or award alternative Prizes where needed to comply with local laws. If a winner is located in a country where prizes cannot be awarded, then they are not eligible to receive a prize.

c. If you are entering as a representative of a company, educational institution or other legal entity, or on behalf of your employer, these rules are binding on you, individually, and the entity you represent or where you are an employee. If you are acting within the scope of your employment, or as an agent of another party, you warrant that such party or your employer has full knowledge of your actions and has consented thereto, including your potential receipt of a Prize. You further warrant that your actions do not violate your employer's or entity's policies and procedures.

d. The Competition Sponsor reserves the right to verify eligibility and to adjudicate on any dispute at any time. If you provide any false information relating to the Competition concerning your identity, residency, mailing address, telephone number, email address, ownership of right, or information required for entering the Competition, you may be immediately disqualified from the Competition.

#### 2. SPONSOR AND HOSTING PLATFORM

The Competition is sponsored by Competition Sponsor named above. The Competition is hosted on behalf of Competition Sponsor by Kaggle. Kaggle is an independent contractor of Competition Sponsor, and is not a party to this or any agreement between you and Competition Sponsor. You understand that Kaggle has no responsibility with respect to selecting the potential Competition winner(s) or awarding any Prizes. Kaggle will perform certain administrative functions relating to hosting the Competition, and you agree to abide by the provisions relating to Kaggle under these Rules. As a Kaggle.com account holder and user of the Kaggle competition platform, remember you have accepted and are subject to the [Kaggle Terms of Use](http://www.kaggle.com/terms) in addition to these Rules.

#### 3. COMPETITION PERIOD

For the purposes of Prizes, the Competition will run from the Start Date and time to the Final Submission Deadline (such duration, the “**Competition Period**”). The Competition Timeline is subject to change, and Competition Sponsor may introduce additional hurdle deadlines during the Competition Period. Any updated or additional deadlines will be publicized on the Competition Website. It is your responsibility to check the Competition Website regularly to stay informed of any deadline changes. YOU ARE RESPONSIBLE FOR DETERMINING THE CORRESPONDING TIME ZONE IN YOUR LOCATION.

#### 4. COMPETITION ENTRY

a. NO PURCHASE REQUIRED TO ENTER OR WIN. To enter the Competition, you must register on the Competition Website prior to the Entry Deadline, and follow the instructions for developing and entering your Submission through the Competition Website. Your Submissions must be made in the manner and format, and in compliance with all other requirements, stated on the Competition Website (the "**Requirements**"). Submissions must be received before any Submission deadlines stated on the Competition Website. Submissions not received by the stated deadlines will not be eligible to receive a Prize.

b. Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records.

c. If the Competition is a multi-stage competition with temporally separate training and/or test data, one or more valid Submissions may be required during each Competition stage in the manner described on the Competition Website in order for the Submissions to be Prize eligible.

d. Submissions are void if they are in whole or part illegible, incomplete, damaged, altered, counterfeit, obtained through fraud, or late. Competition Sponsor reserves the right to disqualify any entrant who does not follow these Rules, including making a Submission that does not meet the Requirements.

#### 5. INDIVIDUALS AND TEAMS

a. Individual Account. You may make Submissions only under one unique Kaggle.com account. You will be disqualified if you make Submissions through more than one Kaggle.com account, or attempt to falsify an account to act as your proxy. You may submit up to the maximum number of Submissions per day as specified on the Competition Website.

b. Teams. If permitted under the Competition Website guidelines, multiple individuals may collaborate as a Team; however, you may join or form only one Team. Each Team member must be a single individual with a separate Kaggle.com account. You must register individually for the Competition before joining a Team. You must confirm your Team membership to make it official by responding to the Team notification message sent to your Kaggle.com account. Team membership may not exceed the Maximum Team Size stated on the Competition Website.

c. Team Merger. Teams (or individual Participants) may request to merge via the Competition Website. Team mergers may be allowed provided that: (i) the combined Team does not exceed the Maximum Team Size; (ii) the number of Submissions made by the merging Teams does not exceed the number of Submissions permissible for one Team at the date of the merger request; (iii) the merger is completed before the earlier of: any merger deadline or the Competition deadline; and (iv) the proposed combined Team otherwise meets all the requirements of these Rules.

d. Private Sharing. No private sharing outside of Teams. Privately sharing code or data outside of Teams is not permitted. It's okay to share code if made available to all Participants on the forums.

#### 6. SUBMISSION CODE REQUIREMENTS

a. Private Code Sharing. Unless otherwise specifically permitted under the Competition Website or Competition Specific Rules above, during the Competition Period, you are not allowed to privately share source or executable code developed in connection with or based upon the Competition Data or other source or executable code relevant to the Competition (“**Competition Code**”). This prohibition includes sharing Competition Code between separate Teams, unless a Team merger occurs. Any such sharing of Competition Code is a breach of these Competition Rules and may result in disqualification.

b. Open Source. You hereby license your Submission and the source code used to generate the Submission under the Open Source Initiative  license presented on the Competition Website (see [http://www.opensource.org](http://www.opensource.org)) that in no event limits commercial use of such code or model containing or depending on such code. In the event that input data or pretrained models with an incompatible license are used to generate your winning solution, you do not need to grant an open source license in the preceding sentence for that data and/or model(s).

c. For generally commercially available software that you used to generate your Submission that is not owned by you, but that can be procured by the Competition Sponsor at a cost that does not exceed the amount of a prize in the competition, you do not need to grant the license in the preceding Section for that software.

#### 7. DETERMINING WINNERS

a. Each Submission will be scored and/or ranked by the evaluation metric, stated on the Competition Website. During the Competition Period, the current ranking will be visible on the Competition Website's Public Leaderboard. The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules. The Public Leaderboard will be based on the public test set and the Private Leaderboard will be based on the private test set.

b. In the event of a tie, the Submission that was entered first to the Competition will be the winner. In the event a potential winner is disqualified for any reason, the Submission that received the next highest score rank will be chosen as the potential winner.

#### 8. NOTIFICATION OF WINNERS & DISQUALIFICATION

a. The potential winner(s) will be notified by email.

b. If a potential winner (i) does not respond to the notification attempt within one (1) week from the first notification attempt or (ii) notifies Kaggle within one week after the Final Submission Deadline that the potential winner does not want to be nominated as a winner or does not want to receive a Prize, then, in each case (i) and (ii) such potential winner will not receive any Prize, and an alternate potential winner will be selected from among all eligible entries received based on the Competition’s judging criteria.

c. In case (i) and (ii) above Kaggle may disqualify the Participant.  However, in case (ii) above, if requested by Kaggle, such potential winner may provide code and documentation to verify the Participant’s compliance with these Rules. If the potential winner provides code and documentation to the satisfaction of Kaggle, the Participant will not be disqualified pursuant to this paragraph.

d. Competition Sponsor reserves the right to disqualify any Participant from the Competition if the Competition Sponsor reasonably believes that the Participant has attempted to undermine the legitimate operation of the Competition by cheating, deception, or other unfair playing practices or abuses, threatens or harasses any other Participants, Competition Sponsor or Kaggle.

e. A disqualified Participant may be removed from the Competition leaderboard, at Kaggle's sole discretion. If a Participant is removed from the Competition Leaderboard, additional winning features associated with the Kaggle competition platform, for example Kaggle points or medals, may also not be awarded.

f. The final leaderboard list will be publicly displayed at Kaggle.com. Determinations of Competition Sponsor are final and binding.

#### 9. PRIZES

a. Prize(s) are as described on the Competition Website and are only available for winning during the time period described on the Competition Website. The odds of winning any Prize depends on the number of eligible Submissions received during the Competition Period and the skill of the Participants.

b. All Prizes are subject to Competition Sponsor's review and verification of the Participant’s eligibility and compliance with these Rules, and the compliance of the winning Submissions with the Submissions Requirements. In the event that the Submission demonstrates non-compliance with these Competition Rules, Competition Sponsor may at its discretion take either of the following actions: (i) disqualify the Submission(s); or (ii) require the potential winner to remediate within one week after notice all issues identified in the Submission(s) (including, without limitation, the resolution of license conflicts, the fulfillment of all obligations required by software licenses, and the removal of any software that violates the software restrictions).

c. A potential winner may decline to be nominated as a Competition Winner in accordance with Section C(8)(b).

d. Potential winners must return all required Prize acceptance documents within two (2) weeks following notification of such required documents, or such potential winner will be deemed to have forfeited the prize and another potential winner will be selected. Prize(s) will be awarded within approximately thirty (30) days after receipt by Competition Sponsor or Kaggle of the required Prize acceptance documents. Transfer or assignment of a Prize is not allowed.

e. You are not eligible to receive any Prize if you do not meet the Eligibility requirements in Section C(1).

f. If a Team wins a monetary Prize, the Prize money will be allocated in even shares between the eligible Team members, unless the Team unanimously opts for a different Prize split and notifies Kaggle before Prizes are issued.

#### 10. TAXES

ALL TAXES IMPOSED ON PRIZES ARE THE SOLE RESPONSIBILITY OF THE WINNERS. Payments to potential winners are subject to the express requirement that they submit all documentation requested by Competition Sponsor or Kaggle for compliance with applicable state, federal, local and foreign (including provincial) tax reporting and withholding requirements. Prizes will be net of any taxes that Competition Sponsor is required by law to withhold. If a potential winner fails to provide any required documentation or comply with applicable laws, the Prize may be forfeited and Competition Sponsor may select an alternative potential winner. Any winners who are U.S. residents will receive an IRS Form-1099 in the amount of their Prize.

#### 11. GENERAL CONDITIONS

You will comply with all applicable federal, state, provincial and local laws and regulations.

#### 12. PUBLICITY

You grant to Competition Sponsor and Kaggle and its affiliates an unrestricted, sublicensable, assignable, irrevocable, perpetual, worldwide, royalty-free license to your name, voice, image, persona, likeness, and performance in any audio, visual, and audiovisual recordings (including, but not limited to, photographs, digital images, digital video, digital audio, video tape, and audio tape) taken or to be taken of you by or on behalf of Kaggle (the “**Content**”) in the Competition listed above. This license includes without limitation the right to (i) reproduce, create derivative works of, and otherwise use the Content, in whole or in part, in any manner or in combination with any other material (the “**Works**”); and (ii) publicly display, publicly perform, sell, rent, distribute (directly or indirectly), transmit, or broadcast the Works.You further acknowledge that this license grants Kaggle the right to include Content in end-of-the-year recaps, Kaggle events, award show submissions, and fixed media for award shows. You waive all rights and release Kaggle from, and hold Kaggle harmless from, any claim, whether now known or unknown, relating to the use and exploitation of the Content.

#### 13. PRIVACY

a. You acknowledge and agree that Competition Sponsor and Kaggle may collect, store, share and otherwise use personally identifiable information provided by you during the Kaggle.com account registration process and the Competition, including but not limited to, name, mailing address, phone number, and email address (“**Personal Information**”). Kaggle acts as an independent controller with regard to its collection, storage, sharing, and other use of this Personal Information, and will use this Personal Information in accordance with its [Privacy Policy](http://www.kaggle.com/privacy), including for administering the Competition. As a Kaggle.com account holder, you have the right to request access to, review, rectification, portability or deletion of any personal data held by Kaggle about you by logging into your account and/or contacting [Kaggle Support](http://www.kaggle.com/contact).

b. As part of Competition Sponsor performing this contract between you and the Competition Sponsor, Kaggle will transfer your Personal Information to Competition Sponsor, which acts as an independent controller with regard to this Personal Information. As a controller of such Personal Information, Competition Sponsor agrees to comply with all U.S. and foreign data protection obligations with regard to your Personal Information. Kaggle will transfer your Personal Information to Competition Sponsor in the country specified in the Competition Sponsor Address listed above, which may be a country outside the country of your residence. Such country may not have privacy laws and regulations similar to those of the country of your residence.

#### 14. WARRANTY, INDEMNITY AND RELEASE

a. You warrant that your Submission is your own original work and, as such, you are the sole and exclusive owner and rights holder of the Submission, and you have the right to make the Submission and grant all required licenses. You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; or (ii) otherwise violates any applicable U.S. or foreign state or federal law.

b. To the maximum extent permitted by law, you indemnify and agree to keep indemnified Competition Entities at all times from and against any liability, claims, demands, losses, damages, costs and expenses resulting from any of your acts, defaults or omissions and/or a breach of any warranty set forth herein. To the maximum extent permitted by law, you agree to defend, indemnify and hold harmless the Competition Entities from and against any and all claims, actions, suits or proceedings, as well as any and all losses, liabilities, damages, costs and expenses (including reasonable attorneys fees) arising out of or accruing from: (i) your Submission or other material uploaded or otherwise provided by you that infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; (ii) any misrepresentation made by you in connection with the Competition; (iii) any non-compliance by you with these Rules or any applicable U.S. or foreign state or federal law; (iv) claims brought by persons or entities other than the parties to these Rules arising from or related to your involvement with the Competition; and (v) your acceptance, possession, misuse or use of any Prize, or your participation in the Competition and any Competition-related activity.

c. You hereby release Competition Entities from any liability associated with: (a) any malfunction or other problem with the Competition Website; (b) any error in the collection, processing, or retention of any Submission; or (c) any typographical or other error in the printing, offering or announcement of any Prize or winners.

#### 15. INTERNET

Competition Entities are not responsible for any malfunction of the Competition Website or any late, lost, damaged, misdirected, incomplete, illegible, undeliverable, or destroyed Submissions or entry materials due to system errors, failed, incomplete or garbled computer or other telecommunication transmission malfunctions, hardware or software failures of any kind, lost or unavailable network connections, typographical or system/human errors and failures, technical malfunction(s) of any telephone network or lines, cable connections, satellite transmissions, servers or providers, or computer equipment, traffic congestion on the Internet or at the Competition Website, or any combination thereof, which may limit a Participant’s ability to participate.

#### 16. RIGHT TO CANCEL, MODIFY OR DISQUALIFY

If for any reason the Competition is not capable of running as planned, including infection by computer virus, bugs, tampering, unauthorized intervention, fraud, technical failures, or any other causes which corrupt or affect the administration, security, fairness, integrity, or proper conduct of the Competition, Competition Sponsor and Kaggle each reserves the right to cancel, terminate, modify or suspend the Competition. Competition Sponsor and Kaggle each further reserves the right to disqualify any Participant who tampers with, undermines, or otherwise damages the submission process or any other part of the Competition or Competition Website. Any attempt by a Participant to deliberately damage any website, including the Competition Website, or undermine the legitimate operation of the Competition is a violation of criminal and civil laws. Should such an attempt be made, Competition Sponsor and Kaggle each reserves the right to disqualify and seek damages, equitable relief, and any available remedy from any such Participant to the fullest extent of the applicable law.

#### 17. NOT AN OFFER OR CONTRACT OF EMPLOYMENT

Under no circumstances will the entry of a Submission, the awarding of a Prize, or anything in these Rules be construed as an offer or contract of employment with Competition Sponsor or any of the Competition Entities. You acknowledge that you have submitted your Submission voluntarily and not in confidence or in trust. You acknowledge that no confidential, fiduciary, agency, employment or other similar relationship is created between you and Competition Sponsor or any of the Competition Entities by your acceptance of these Rules or your entry of your Submission.

#### 18. DEFINITIONS

"Competition Data" are the data or datasets available from the Competition Website for the purpose of use in the Competition, including any prototype or executable code provided on the Competition Website. The Competition Data will contain private and public test sets. Which data belongs to which set will not be made available to Participants.

An “Entry” is when a Participant has joined, signed up, or accepted the rules of a competition. Entry is required to make a Submission to a competition.

“Final Submission” is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user, that is/are used for final placement on the competition leaderboard.

“Participant” or “Participant User” is an individual who participates in a competition by entering the competition and making a Submission.

“Private Leaderboard” is a ranked display of Participants’ Submission scores against the private test set. The Private Leaderboard determines the final standing in the competition.

“Public Leaderboard” is a ranked display of Participants’ Submission scores against a representative sample of the test data. This leaderboard is visible throughout the competition.

“Sponsor” is responsible for hosting the competition, which includes but is not limited to providing the data for the competition, determining winners, and enforcing competition rules.

“Submission” is anything provided by the Participant to the Sponsor to be evaluated for competition purposes and determine leaderboard position. A Submission may be made as a model, notebook, prediction file, or other format as determined by the Sponsor.

“Team” is one or more Participants participating together in a Kaggle competition, by officially merging together as a Team within the competition platform.

# PAGE: abstract

Every oil, gas, water or geothermal well is a hole into a place nobody can see. To find out what is down there, engineers lower instruments into the borehole and record how the rocks and the fluids in them behave at every depth: how radioactive the rock is, how well it conducts electricity, how dense and how porous it is, how fast the drill was moving. The result is a **well log**: a long strip with several tracks, and in every track one or more curves, each one a measurement plotted against depth.

Well logs are the language the subsurface is described in. Decisions about where to drill, where to complete a well, how much a reservoir holds and where the next well should go are made by reading them. For decades logs were printed on paper, and a very large part of the world's well history survives only as **scans** of those prints. A computer cannot use a picture of a curve: to compare wells, to build a model of a field, to train an algorithm, you need the curve as **numbers**. Today those numbers are produced by hand: an operator follows each line with a mouse, track by track, well by well. It is slow, expensive and it is the bottleneck of using legacy data.

**Your task:** for every scanned well log, return the curves traced as polylines. Your curves are compared with the curves drawn by professional annotators, and the score (Curve-PQ) rewards following each curve as one continuous line, without inventing lines that are not there.


# PAGE: foundational-rules

The following Kaggle Competition Foundational Rules (“ Foundational Rules ”) apply to every competition regardless of whether the Sponsor creates competition-specific rules. Any competition-specific rules provided by the Sponsor are in addition to these rules, and in the case of any conflict or inconsistency, these Foundational Rules control and nullify contrary competition-specific rules.
###GENERAL COMPETITION RULES - BINDING AGREEMENT
####1. ELIGIBILITY
a. To be eligible to enter the Competition, you must be:</h5>
1. a registered account holder at Kaggle.com; </h6>
2. the older of 18 years old or the age of majority in your jurisdiction of residence (unless otherwise agreed to by Competition Sponsor and appropriate parental/guardian consents have been obtained by Competition Sponsor); </h6>
3. not a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, or North Korea; and</h6>
4. not a person or representative of an entity under U.S. export controls or sanctions (see: [https://www.treasury.gov/resourcecenter/sanctions/Programs/Pages/Programs.aspx][1]).</h6>

b. Competitions are open to residents of the United States and worldwide, except that if you are a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, North Korea, or are subject to U.S. export controls or sanctions, you may not enter the Competition. Other local rules and regulations may apply to you, so please check your local laws to ensure that you are eligible to participate in skills-based competitions. The Competition Host reserves the right to forego or award alternative Prizes where needed to comply with local laws. If a winner is located in a country where prizes cannot be awarded, then they are not eligible to receive a prize.</h5>

c. If you are entering as a representative of a company, educational institution or other legal entity, or on behalf of your employer, these rules are binding on you, individually, and the entity you represent or where you are an employee. If you are acting within the scope of your employment, or as an agent of another party, you warrant that such party or your employer has full knowledge of your actions and has consented thereto, including your potential receipt of a Prize. You further warrant that your actions do not violate your employer's or entity's policies and procedures.</h5>   

d. The Competition Sponsor reserves the right to verify eligibility and to adjudicate on any dispute at any time. If you provide any false information relating to the Competition concerning your identity, residency, mailing address, telephone number, email address, ownership of right, or information required for entering the Competition, you may be immediately disqualified from the Competition.</h5>

####2. SPONSOR AND HOSTING PLATFORM

a. The Competition is sponsored by Competition Sponsor named above. The Competition is hosted on behalf of Competition Sponsor by Kaggle Inc. ("Kaggle"). Kaggle is an independent contractor of Competition Sponsor, and is not a party to this or any agreement between you and Competition Sponsor. You understand that Kaggle has no responsibility with respect to selecting the potential Competition winner(s) or awarding any Prizes. Kaggle will perform certain administrative functions relating to hosting the Competition, and you agree to abide by the provisions relating to Kaggle under these Rules. As a Kaggle.com account holder and user of the Kaggle competition platform, remember you have accepted and are subject to the Kaggle Terms of Service at [www.kaggle.com/terms][2] in addition to these Rules.</h5>

####3. COMPETITION PERIOD
a. For the purposes of Prizes, the Competition will run from the Start Date and time to the Final Submission Deadline (such duration the “Competition Period”). The Competition Timeline is subject to change, and Competition Sponsor may introduce additional hurdle deadlines during the Competition Period. Any updated or additional deadlines will be publicized on the Competition Website. It is your responsibility to check the Competition Website regularly to stay informed of any deadline changes. YOU ARE RESPONSIBLE FOR DETERMINING THE CORRESPONDING TIME ZONE IN YOUR LOCATION.</h5>

####4. COMPETITION ENTRY
a. NO PURCHASE NECESSARY TO ENTER OR WIN. To enter the Competition, you must register on the Competition Website prior to the Entry Deadline, and follow the instructions for developing and entering your Submission through the Competition Website. Your Submissions must be made in the manner and format, and in compliance with all other requirements, stated on the Competition Website (the "Requirements"). Submissions must be received before any Submission deadlines stated on the Competition Website. Submissions not received by the stated deadlines will not be eligible to receive a Prize.</h5>
b. Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records.</h5>
c. If the Competition is a multi-stage competition with temporally separate training and/or test data, one or more valid Submissions may be required during each Competition stage in the manner described on the Competition Website in order for the Submissions to be Prize eligible.</h5>
d. Submissions are void if they are in whole or part illegible, incomplete, damaged, altered, counterfeit, obtained through fraud, or late. Competition Sponsor reserves the right to disqualify any entrant who does not follow these Rules, including making a Submission that does not meet the Requirements. </h5>

####5. INDIVIDUALS AND TEAMS
a. Individual Account. You may make Submissions only under one, unique Kaggle.com account. You will be disqualified if you make Submissions through more than one Kaggle account, or attempt to falsify an account to act as your proxy. You may submit up to the maximum number of Submissions per day as specified on the Competition Website. </h5>
b. Teams. If permitted under the Competition Website guidelines, multiple individuals may collaborate as a Team; however, you may join or form only one Team. Each Team member must be a single individual with a separate Kaggle account. You must register individually for the Competition before joining a Team. You must confirm your Team membership to make it official by responding to the Team notification message sent to your Kaggle account. Team membership may not exceed the Maximum Team Size stated on the Competition Website.</h5>
c. Team Merger. Teams may request to merge via the Competition Website. Team mergers may be allowed provided that: (i) the combined Team does not exceed the Maximum Team Size; (ii) the number of Submissions made by the merging Teams does not exceed the number of Submissions permissible for one Team at the date of the merger request; (iii) the merger is completed before the earlier of: any merger deadline or the Competition deadline; and (iv) the proposed combined Team otherwise meets all the requirements of these Rules. </h5>
d. Private Sharing. No private sharing outside of Teams. Privately sharing code or data outside of Teams is not permitted. It's okay to share code if made available to all Participants on the forums.</h5>

####6. SUBMISSION CODE REQUIREMENTS
a. Private Code Sharing. Unless otherwise specifically permitted under the Competition Website or Competition Specific Rules above, during the Competition Period, you are not allowed to privately share source or executable code developed in connection with or based upon the Competition Data or other source or executable code relevant to the Competition (“Competition Code”). This prohibition includes sharing Competition Code between separate Teams, unless a Team merger occurs. Any such sharing of Competition Code is a breach of these Competition Rules and may result in disqualification.</h5>
b. Public Code Sharing. You are permitted to publicly share Competition Code, provided that such public sharing does not violate the intellectual property rights of any third party. If you do choose to share Competition Code or other such code, you are required to share it on Kaggle.com on the discussion forum or notebooks associated specifically with the Competition for the benefit of all competitors. By so sharing, you are deemed to have licensed the shared code under an Open Source Initiative-approved license (see [www.opensource.org][3]) that in no event limits commercial use of such Competition Code or model containing or depending on such Competition Code.</h5>
c. Use of Open Source. Unless otherwise stated in the Specific Competition Rules above, if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license (see [www.opensource.org][4]) that in no event limits commercial use of such code or model containing or depending on such code.</h5>

####7. DETERMINING WINNERS
a. Each Submission will be scored and ranked by the evaluation metric stated on the Competition Website. During the Competition Period, the current ranking will be visible on the Competition Website's Public Leaderboard. The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules. The Public Leaderboard will be based on the public test set and the Private Leaderboard will be based on the private test set.</h5>
b. In the event of a tie, the Submission that was entered first to the Competition will be the winner. In the event a potential winner is disqualified for any reason, the Submission that received the next highest score rank will be chosen as the potential winner.</h5>

####8. NOTIFICATION OF WINNERS & DISQUALIFICATION
a. The potential winner(s) will be notified by email.</h5> 
b. If a potential winner (i) does not respond to the notification attempt within one (1) week from the first notification attempt or (ii) notifies Kaggle within one week after the Final Submission Deadline that the potential winner does not want to be nominated as a winner or does not want to receive a Prize, then, in each case (i) and (ii) such potential winner will not receive any Prize, and an alternate potential winner will be selected from among all eligible entries received based on the Competition’s judging criteria.</h5>
c. In case (i) and (ii) above Kaggle may disqualify the Participant.  However, in case (ii) above, if requested by Kaggle, such potential winner may provide code and documentation to verify the Participant’s compliance with these Rules. If the potential winner provides code and documentation to the satisfaction of Kaggle, the Participant will not be disqualified pursuant to this paragraph.</h5>
d. Competition Sponsor reserves the right to disqualify any Participant from the Competition if the Competition Sponsor reasonably believes that the Participant has attempted to undermine the legitimate operation of the Competition by cheating, deception, or other unfair playing practices or abuses, threatens or harasses any other Participants, Competition Sponsor or Kaggle.</h5>
e. A disqualified Participant may be removed from the Competition leaderboard, at Kaggle's sole discretion. If a Participant is removed from the Competition Leaderboard, additional winning features associated with the Kaggle competition platform, for example Kaggle points or medals, may also not be awarded.</h5>
f. The final leaderboard list will be publicly displayed at Kaggle.com. Determinations of Competition Sponsor are final and binding.</h5>

####9. PRIZES
a. Prize(s) are as described on the Competition Website and are only available for winning during the time period described on the Competition Website. The odds of winning any Prize depends on the number of eligible Submissions received during the Competition Period and the skill of the Participants. </h5>
b. All Prizes are subject to Competition Sponsor's review and verification of the Participant’s eligibility and compliance with these Rules, and the compliance of the winning Submissions with the Submissions Requirements. In the event that the Submission demonstrates non-compliance with these Competition Rules, Competition Sponsor may at its discretion take either of the following actions: (i) disqualify the Submission(s); or (ii) require the potential winner to remediate within one week after notice all issues identified in the Submission(s) (including, without limitation, the resolution of license conflicts, the fulfillment of all obligations required by software licenses, and the removal of any software that violates the software restrictions).</h5>
c. A potential winner may decline to be nominated as a Competition winner in accordance with Section 3.8.</h5>
d. Potential winners must return all required Prize acceptance documents within two (2) weeks following notification of such required documents, or such potential winner will be deemed to have forfeited the prize and another potential winner will be selected. Prize(s) will be awarded within approximately thirty (30) days after receipt by Competition Sponsor or Kaggle of the required Prize acceptance documents. Transfer or assignment of a Prize is not allowed. </h5>
e. You are not eligible to receive any Prize if you do not meet the Eligibility requirements in Section 2.7 and Section 3.1 above.</h5>
f. If a Team wins a monetary Prize, the Prize money will be allocated in even shares between the eligible Team members, unless the Team unanimously opts for a different Prize split and notifies Kaggle before Prizes are issued.</h5>

####10. TAXES
a. ALL TAXES IMPOSED ON PRIZES ARE THE SOLE RESPONSIBILITY OF THE WINNERS. Payments to potential winners are subject to the express requirement that they submit all documentation requested by Competition Sponsor or Kaggle for compliance with applicable state, federal, local and foreign (including provincial) tax reporting and withholding requirements. Prizes will be net of any taxes that Competition Sponsor is required by law to withhold. If a potential winner fails to provide any required documentation or comply with applicable laws, the Prize may be forfeited and Competition Sponsor may select an alternative potential winner. Any winners who are U.S. residents will receive an IRS Form-1099 in the amount of their Prize.</h5>

####11. GENERAL CONDITIONS
a. All federal, state, provincial and local laws and regulations apply.</h5>

####12. PUBLICITY
a. You agree that Competition Sponsor, Kaggle and its affiliates may use your name and likeness for advertising and promotional purposes without additional compensation, unless prohibited by law.</h5>

####13. PRIVACY
a. You acknowledge and agree that Competition Sponsor and Kaggle may collect, store, share and otherwise use personally identifiable information provided by you during the Kaggle account registration process and the Competition, including but not limited to, name, mailing address, phone number, and email address (“Personal Information”). Kaggle acts as an independent controller with regard to its collection, storage, sharing, and other use of this Personal Information, and will use this Personal Information in accordance with its Privacy Policy <[www.kaggle.com/privacy][6]>, including for administering the Competition. As a Kaggle.com account holder, you have the right to request access to, review, rectification, portability or deletion of any personal data held by Kaggle about you by logging into your account and/or contacting Kaggle Support at <[www.kaggle.com/contact][7]>.</h5>
b. As part of Competition Sponsor performing this contract between you and the Competition Sponsor, Kaggle will transfer your Personal Information to Competition Sponsor, which acts as an independent controller with regard to this Personal Information. As a controller of such Personal Information, Competition Sponsor agrees to comply with all U.S. and foreign data protection obligations with regard to your Personal Information. Kaggle will transfer your Personal Information to Competition Sponsor in the country specified in the Competition Sponsor Address listed above, which may be a country outside the country of your residence. Such country may not have privacy laws and regulations similar to those of the country of your residence.</h5>

####14. WARRANTY, INDEMNITY AND RELEASE 
a. You warrant that your Submission is your own original work and, as such, you are the sole and exclusive owner and rights holder of the Submission, and you have the right to make the Submission and grant all required licenses.  You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; or (ii) otherwise violates any applicable U.S. or foreign state or federal law.</h5>
b. To the maximum extent permitted by law, you indemnify and agree to keep indemnified Competition Entities at all times from and against any liability, claims, demands, losses, damages, costs and expenses resulting from any of your acts, defaults or omissions and/or a breach of any warranty set forth herein. To the maximum extent permitted by law, you agree to defend, indemnify and hold harmless the Competition Entities from and against any and all claims, actions, suits or proceedings, as well as any and all losses, liabilities, damages, costs and expenses (including reasonable attorneys fees) arising out of or accruing from: (a) your Submission or other material uploaded or otherwise provided by you that infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; (b) any misrepresentation made by you in connection with the Competition; (c) any non-compliance by you with these Rules or any applicable U.S. or foreign state or federal law; (d) claims brought by persons or entities other than the parties to these Rules arising from or related to your involvement with the Competition; and (e) your acceptance, possession, misuse or use of any Prize, or your participation in the Competition and any Competition-related activity.</h5>
c. You hereby release Competition Entities from any liability associated with: (a) any malfunction or other problem with the Competition Website; (b) any error in the collection, processing, or retention of any Submission; or (c) any typographical or other error in the printing, offering or announcement of any Prize or winners.</h5>

####15. INTERNET
a. Competition Entities are not responsible for any malfunction of the Competition Website or any late, lost, damaged, misdirected, incomplete, illegible, undeliverable, or destroyed Submissions or entry materials due to system errors, failed, incomplete or garbled computer or other telecommunication transmission malfunctions, hardware or software failures of any kind, lost or unavailable network connections, typographical or system/human errors and failures, technical malfunction(s) of any telephone network or lines, cable connections, satellite transmissions, servers or providers, or computer equipment, traffic congestion on the Internet or at the Competition Website, or any combination thereof, which may limit a Participant’s ability to participate.</h5>

####16. RIGHT TO CANCEL, MODIFY OR DISQUALIFY
a. If for any reason the Competition is not capable of running as planned, including infection by computer virus, bugs, tampering, unauthorized intervention, fraud, technical failures, or any other causes which corrupt or affect the administration, security, fairness, integrity, or proper conduct of the Competition, Competition Sponsor reserves the right to cancel, terminate, modify or suspend the Competition. Competition Sponsor further reserves the right to disqualify any Participant who tampers with the submission process or any other part of the Competition or Competition Website.  Any attempt by a Participant to deliberately damage any website, including the Competition Website, or undermine the legitimate operation of the Competition is a violation of criminal and civil laws. Should such an attempt be made, Competition Sponsor and Kaggle each reserves the right to seek damages from any such Participant to the fullest extent of the applicable law.</h5>

####17. NOT AN OFFER OR CONTRACT OF EMPLOYMENT
a. Under no circumstances will the entry of a Submission, the awarding of a Prize, or anything in these Rules be construed as an offer or contract of employment with Competition Sponsor or any of the Competition Entities. You acknowledge that you have submitted your Submission voluntarily and not in confidence or in trust. You acknowledge that no confidential, fiduciary, agency, employment or other similar relationship is created between you and Competition Sponsor or any of the Competition Entities by your acceptance of these Rules or your entry of your Submission.</h5>

####18. DEFINITIONS
a. "Competition Data" are the data or datasets available from the Competition Website for the purpose of use in the Competition, including any prototype or executable code provided on the Competition Website. The Competition Data will contain private and public test sets. Which data belongs to which set will not be made available to Participants. </h5>
b. An “Entry” is when a Participant has joined, signed up, or accepted the rules of a competition. Entry is required to make a Submission to a competition.</h5>
c. A “Final Submission” is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user, that is/are used for final placement on the competition leaderboard.</h5>
d. A “Participant” or “Participant User” is an individual who participates in a competition by entering the competition and making a Submission.</h5>
e. The “Private Leaderboard” is a ranked display of Participants’ Submission scores against the private test set. The Private Leaderboard determines the final standing in the competition.</h5>
f. The “Public Leaderboard” is a ranked display of Participants’ Submission scores against a representative sample of the test data. This leaderboard is visible throughout the competition.</h5>
g. A “Sponsor” is responsible for hosting the competition, which includes but is not limited to providing the data for the competition, determining winners, and enforcing competition rules.</h5>
h. A “Submission” is anything provided by the Participant to the Sponsor to be evaluated for competition purposes and determine leaderboard position. A Submission may be made as a model, notebook, prediction file, or other format as determined by the Sponsor.</h5>
i. A “Team” is one or more Participants participating together in a Kaggle competition, by officially merging together as a Team within the competition platform.</h5>

  [1]: https://www.treasury.gov/resource-center/sanctions/Programs/Pages/Programs.aspx
  [2]: http://www.kaggle.com/terms
  [3]: http://www.opensource.org
  [4]: http://www.opensource.org
  [5]: https://www.kaggle.com/WinningModelDocumentationGuidelines
  [6]: http://www.kaggle.com/privacy
  [7]: http://www.kaggle.com/contact


# PAGE: Prizes

| Place | Prize |
|---|---|
| 1st | **$3,001** |
| 2nd to 8th | **$1,000** each |
| **Total** | **$10,001** |

Prizes are paid to the eight best participants (teams) on the **private leaderboard**, subject to the Competition Rules. To receive a prize, winners must hand over to the organisers the full code that reproduces their submission, with a description of the solution, as described in the Rules. Publishing the code is not required.
