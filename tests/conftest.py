"""Keep unit tests independent of local credentials and network services."""
import os

os.environ["OFFLINE_MODE"] = "true"
os.environ["LOCAL_ON_FIXTURES"] = "false"
os.environ["JOB_ADDONS"] = ""
os.environ["ENABLE_PLAN_APPROVAL"] = "false"
os.environ["ADZUNA_TOTAL_LIMIT"] = ""
os.environ["ADZUNA_CACHE_SECONDS"] = "0"
os.environ["ADZUNA_APP_ID"] = ""
os.environ["ADZUNA_APP_KEY"] = ""
