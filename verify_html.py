import re
c = open("frontend/index.html", encoding="utf-8").read()
link_tag   = bool(re.search(r'href=["\']style\.css["\']', c))
script_tag = bool(re.search(r'src=["\']app\.js["\']', c))
style_block  = "<style>" in c
script_block = "<script>" in c
print("External <link> tag removed :", not link_tag)
print("External <script> tag removed:", not script_tag)
print("Inline <style> block present :", style_block)
print("Inline <script> block present:", script_block)
print("Total file size              :", len(c), "chars")
