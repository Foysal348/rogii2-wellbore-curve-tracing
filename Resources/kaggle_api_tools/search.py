import os,json,sys
os.environ["KAGGLE_CONFIG_DIR"]=r"D:\Machine Learning 1 Year Challenge\Kaggle\.kaggle_home_foysal\.kaggle"
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
from kagglesdk.search.types.search_api_service import *
from kagglesdk.search.types.search_enums import DocumentType
q,dt,out=sys.argv[1],sys.argv[2],sys.argv[3]
docs=[];tok=None
with api.build_kaggle_client() as kc:
  for _ in range(5):
    r=ListEntitiesRequest(); f=ListEntitiesFilters(); f.query=q; f.document_types=[getattr(DocumentType,dt)]; r.filters=f; r.page_size=100
    if tok: r.page_token=tok
    res=kc.search.search_api_client.list_entities(r).to_dict()
    docs+=res.get("documents",[]); tok=res.get("nextPageToken")
    if not tok: break
json.dump(docs,open(out,"w"),indent=1)
for d in docs:
  dd=d.get("discussionDocument") or {}
  print(d.get("votes"),"|",d.get("title"),"|",dd.get("forumName") or "", "|",d.get("id"),d.get("slug"),(d.get("ownerUser") or {}).get("userName",""))
