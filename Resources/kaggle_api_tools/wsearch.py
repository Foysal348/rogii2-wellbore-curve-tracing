import os,json,sys
os.environ["KAGGLE_CONFIG_DIR"]=r"D:\Machine Learning 1 Year Challenge\Kaggle\.kaggle_home_foysal\.kaggle"
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi(); api.authenticate()
from kagglesdk.search.types.search_api_service import *
from kagglesdk.search.types.search_enums import DocumentType
from kagglesdk.discussions.types.search_discussions import *
from kagglesdk.discussions.types.writeup_enums import WriteUpType
q,out=sys.argv[1],sys.argv[2]
docs=[];tok=None
with api.build_kaggle_client() as kc:
  for _ in range(5):
    r=ListEntitiesRequest(); f=ListEntitiesFilters(); f.query=q; f.document_types=[DocumentType.TOPIC]
    df=ApiSearchDiscussionsFilters(); df.write_up_inclusion_type=WriteUpInclusionType(int(sys.argv[3])); df.write_up_types=[WriteUpType.COMPETITION_SOLUTION]; f.discussion_filters=df
    r.filters=f; r.page_size=100
    if tok: r.page_token=tok
    res=kc.search.search_api_client.list_entities(r).to_dict(); docs+=res.get("documents",[]); tok=res.get("nextPageToken")
    if not tok: break
json.dump(docs,open(out,"w",encoding="utf-8"),indent=1)
for d in docs:
  dd=d.get("discussionDocument") or {}
  print(d.get("votes"),"|",d.get("title"),"|",dd.get("forumName"),"|",d["id"],"|",len(dd.get("messageMarkdown") or ""),"|",json.dumps(dd.get("writeUpMetadata"))[:200])
