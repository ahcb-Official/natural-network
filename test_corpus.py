import re
with open("corpus/呐喊.txt", "r", encoding="utf-8") as f:
    content = f.read()
result = re.sub(r'\n+', '\n', content)
result = re.sub(r'\u3000+',' ',result)
result = re.sub(r"<!--.*?-->","", result, flags=re.DOTALL)
print(len(result))

print("换行符数量：", result.count("\n"))
print("连续两个换行：", result.count("\n\n"))
print("空格：",result.count(" "))
print("全角空格:",result.count("\u3000"))
print("Tab 制表符:",result.count("\t"))
print("注释：",result.count("注释："))
print("□注释",result.count("□注释"))
a = result.find("□注释")
target = "□注释"
second = result.find(target, result.find(target) + len(target))
print(result[second-200:second])
print(result[second:second+200])
