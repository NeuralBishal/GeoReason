import os
os.environ.setdefault("SECRET_KEY", "tests-only")
os.environ["GROQ_API_KEY"] = ""
