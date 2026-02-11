import os
import json

import json

correct_columns = ["avg_grade", "total_study_hours", "feedback_count", "age", "gender"]
with open("feature_columns_on_time.json", "w") as f:
    json.dump(correct_columns, f)


print("File JSON berhasil dibuat di models/feature_columns_on_time.json")
