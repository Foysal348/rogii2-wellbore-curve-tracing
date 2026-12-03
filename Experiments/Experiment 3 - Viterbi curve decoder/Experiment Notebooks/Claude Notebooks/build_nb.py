import json, re
src = open("e3_eval_src.py", encoding="utf-8").read()
host = open("host_linking.py", encoding="utf-8").read()
host = host[host.index("def stage_a"):]
src = src.replace("#HOSTCODE", host)
cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": "%%writefile e3_decoder.py\n" + open("e3_decoder.py", encoding="utf-8").read()}]
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:]).strip()
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": chunk.split("\n", 1)[1].strip() + "\n"})
cells.insert(0, cells.pop(1))   # markdown title first
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open("e3-decoder-eval.ipynb", "w", encoding="utf-8"), indent=1)
