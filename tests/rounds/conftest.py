import os

os.environ.setdefault("RECAL_BUCKET", "test-bucket")
# the job-building tests run without tuning files; test_missing_tuning_file_stops_the_round clears this
os.environ.setdefault("RECAL_ALLOW_DESIGN_EF1", "1")
