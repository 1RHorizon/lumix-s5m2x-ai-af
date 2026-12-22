# Dataset licences: OI V7 / ExLPose subsets (S5M2X body/head detector)

Status as of 2026-12-11. This is a working note, not legal advice. Check it with legal before a commercial release.

| dataset (our sources) | annotations | images | commercial use | our handling |
|---|---|---|---|---|
| **Open Images V7** (`oi_dark`, `oi_closeup`, `oi_sleep`, `oi_neg`) | CC BY 4.0, Google LLC (boxes and human-verified image-level labels) | Flickr photos that OI lists as CC BY 2.0. Every selected image has `License = https://creativecommons.org/licenses/by/2.0/` in the OI metadata; OI warns it makes no warranty on per-image licence status | **Yes, with attribution** (CC BY). Credit Google for the annotations and the author of each image | `oi_v7_manifest.csv` holds the per-image author, licence and Flickr landing URL, for attribution. We train on the images and do not redistribute them |
| **ExLPose** (`exlpose_low`; eval: `eval_exlpose_test`, `eval_exlpose_ocn`) | No licence stated on the official project page or GitHub repo (see below) | Captured by the authors (POSTECH CG Lab) | **Unclear → research use only.** Exclude it from any commercially shipped model unless the authors grant permission | Kept as separate sources and files, so a release run can drop it with `train_v2.py --source-share ... exlpose_low=0` or by leaving the file out |

## Open Images V7
- Source: https://storage.googleapis.com/openimages/web/factsfigures_v7.html (licence section). Files used: `oidv6-train-annotations-bbox.csv`, `validation-/test-annotations-bbox.csv`, `oidv7-{train,val,test}-annotations-human-imagelabels.csv`, `oidv7-class-descriptions*.csv`, `bbox_labels_600_hierarchy.json`, image info CSVs. Images came from the official open S3 copy, `s3://open-images-dataset` (CVDF), at the size OI serves.
- Attribution text: "Open Images Dataset V7, Google LLC, annotations licensed under CC BY 4.0; images © their respective Flickr authors, CC BY 2.0 (see oi_v7_manifest.csv)."

## ExLPose
- Source: project page https://cg.postech.ac.kr/researches/ExLPose/ and repo https://github.com/sohyun-l/ExLPose (Lee et al., "Human Pose Estimation in Extremely Low-Light Conditions", CVPR 2023). Data from the authors' Google Drive links in the repo README (the POSTECH mirror was unreachable). Train split: LL/WL pairs `ExLPose_train_{LL,WL}.json`, test `ExLPose_test_LL-{N,H,E}.json`, OCN `ExLPose-OC_test_{A7M3,RICOH3}.json`.
- Licence: the repo `LICENSE` is MIT, but it covers the **code** only. Neither the page nor the README states terms for the **dataset**. GitHub issue #6 "License of Dataset" (opened 2024-08-02) asks exactly this and is still open with no author reply (checked 2026-12-11).
- Use: research / internal evaluation only until the authors confirm terms. ExLPose-OCN (other cameras) is test-only by the authors' split and is kept only as an eval set.

## Tools used for pseudo-labels (GPU steps, pending)
- RT-DETRv4 body/head teacher (Awiros release, Apache-2.0), torchvision Keypoint R-CNN / Faster R-CNN v2 COCO weights (BSD-3 code; COCO-trained weights), Depth Anything V2 Small (Apache-2.0): the same tools as the V2.4 pipeline.

## Existing training sources (not re-verified in this task)
COCO, CrowdHuman, WIDER FACE, UFDD, DARK FACE, ExDark and COCO Human Parts keep whatever status was recorded when they were added. Several of these are commonly distributed for non-commercial research only (e.g. CrowdHuman, WIDER FACE). Audit them separately before a commercial release.
