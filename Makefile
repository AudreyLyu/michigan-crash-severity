# make download   fetch the four SEMCOG layers (about 650 MB)
# make -j3        rebuild every result table
# make paper      numbers, figures and the PDF
PY ?= python
T = outputs/tables
A = analysis
.DELETE_ON_ERROR:
.PHONY: all download tables paper test
all: paper

download:
	$(PY) $A/download.py

# ---- links and tables
data/work/crash_segment.csv.gz: $A/link_roads.py
	$(PY) $A/link_roads.py
data/work/segment_capacity.csv.gz: $A/link_capacity.py
	$(PY) $A/link_capacity.py
$T/01_accounting.csv: data/work/crash_segment.csv.gz data/work/segment_capacity.csv.gz $A/build_tables.py
	$(PY) $A/build_tables.py
B = $T/01_accounting.csv

# ---- night, darkness and severity
$T/02_linkage_validity.csv: $B ; $(PY) $A/linkage_validity.py
$T/24_hourly_ka.csv: $B ; $(PY) $A/hourly_profile.py
$T/20_darkness_same_hour.csv: $B ; $(PY) $A/severity.py darkness
$T/21_deer_omitted_variable.csv: $B ; $(PY) $A/severity.py deer
$T/22_khb_night_gap.csv: $B ; $(PY) $A/severity.py khb --boot 200
$T/23_availability_tiers.csv: $B ; $(PY) $A/severity.py predict
$T/20b_darkness_robustness.csv: $B ; $(PY) $A/darkness_robustness.py
$T/22b_khb_block_sensitivity.csv: $B ; $(PY) $A/khb_sensitivity.py
$T/21b_reversal_scan.csv: $B ; $(PY) $A/population_scan.py
$T/23b_tier_robustness.csv: $T/23_availability_tiers.csv ; $(PY) $A/tier_robustness.py
$T/23c_tier_sensitivity.csv: $T/23_availability_tiers.csv ; $(PY) $A/tier_sensitivity.py

# ---- roads and the capacity screen
$T/11_nb_frequency.csv: $B ; $(PY) $A/roadway.py
$T/14_screen_validation.csv: $B ; $(PY) $A/screen_validation.py
$T/15_screen_robustness.csv: $T/14_screen_validation.csv ; $(PY) $A/screen_robustness.py --boot 100
$T/16_feasibility_frontier.csv: $T/14_screen_validation.csv ; $(PY) $A/feasibility_frontier.py
$T/17_screen_extensions.csv: $T/14_screen_validation.csv ; $(PY) $A/screen_extensions.py

# ---- learned rankings
$T/graph_corridor.npz: $B ; $(PY) $A/build_graph.py
$T/learn_window_B.pkl: $T/graph_corridor.npz ; $(PY) $A/learning_data.py
$T/30_coverage.csv: $B ; $(PY) $A/road_rates.py
$T/31_count_models.csv: $B ; $(PY) $A/count_models.py
$T/18_rank_test.csv: $T/learn_window_B.pkl ; $(PY) $A/rank_models.py all
$T/19_dev.csv: $T/18_rank_test.csv ; $(PY) $A/rank_dev.py dev
$T/21_repeated_splits.csv: $T/19_dev.csv ; $(PY) $A/fix_robustness.py

paper: tables
	$(PY) $A/make_numbers.py
	$(PY) $A/make_figures.py
	$(PY) $A/make_schematics.py
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex
	$(PY) scripts/build_site.py

tables: $(addprefix $T/, 02_linkage_validity.csv 24_hourly_ka.csv 20_darkness_same_hour.csv 21_deer_omitted_variable.csv \
  22_khb_night_gap.csv 23_availability_tiers.csv 20b_darkness_robustness.csv 22b_khb_block_sensitivity.csv \
  21b_reversal_scan.csv 23b_tier_robustness.csv 23c_tier_sensitivity.csv 11_nb_frequency.csv 14_screen_validation.csv \
  15_screen_robustness.csv 16_feasibility_frontier.csv 17_screen_extensions.csv 30_coverage.csv 31_count_models.csv 21_repeated_splits.csv)
