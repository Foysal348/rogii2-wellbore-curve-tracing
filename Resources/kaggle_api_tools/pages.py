import os,json
os.environ["KAGGLE_CONFIG_DIR"]=r"D:\Machine Learning 1 Year Challenge\Kaggle\.kaggle_home_foysal\.kaggle"
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
from kagglesdk.competitions.types.competition_api_service import ApiListCompetitionPagesRequest
R=r"D:\Machine Learning 1 Year Challenge\Kaggle\ROGII Wellbore curves recognition\Resources\competition_files"
with api.build_kaggle_client() as kc:
  r=ApiListCompetitionPagesRequest(); r.competition_name="rogii-2-wellbore-curve-tracing"
  res=kc.competitions.competition_api_client.list_competition_pages(r).to_dict()
  out=""
  for p in res.get("pages",[]): out+=f"\n\n# PAGE: {p.get('name')}\n\n{p.get('content')}"
  open(R+r"\competition_pages.md","w",encoding="utf-8").write(out); print([p.get("name") for p in res.get("pages",[])], len(out))
