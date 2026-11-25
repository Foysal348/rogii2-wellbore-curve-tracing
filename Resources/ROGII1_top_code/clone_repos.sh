#!/usr/bin/env bash
# Re-download the third-party ROGII-1 solution repos (not committed: 1.3 GB, nested git repos).
cd "$(dirname "$0")"
curl -L --retry 5 -C - -o ruby.zip https://codeload.github.com/IAmAValidUsername/kaggle_ROGII_1st_place_solution_Ruby/zip/refs/heads/main && unzip -q -o ruby.zip -d 01_ruby_github && rm ruby.zip   # 1st place, ~790 MB zip
git clone --depth 1 https://github.com/daxiongshu/rogii 23_daxiongshu_github
git clone --depth 1 https://github.com/keithtyser/rogii-wellbore-geology-solution 14_keithtyser_github
git clone --depth 1 https://github.com/PavelSavchenkov/ROGII_Wellbore_Geology_Prediction 29_pavel_github
git clone --depth 1 https://github.com/monim343/ml-competition-work 65_monim_github
git clone --depth 1 https://github.com/dragoshh1984/rogii-wellbore-geology-2026 207_dragoshh_github
git clone --depth 1 https://github.com/Chinozor/rogii-geosteering-bronze x_chinozor_github
