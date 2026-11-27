with open('paper.tex') as f:
    c = f.read()

# restore paper.tex if corrupted
idx = c.find(r'\begin{document}')
if r'\renewenvironment{thebibliography}' in c:
    before = c[:c.find(r'\makeatletter\n\renewenvironment{thebibliography}')]
    after = c[idx:]
    c = before + after

patch = r'''\makeatletter
\def\@listi{\leftmargin\leftmargini \parsep 0\p@ \topsep 2\p@ \itemsep 0\p@}
\makeatother
'''

# Let's see what is currently around \begin{document}
print("Length before:", len(c))
with open('paper.tex', 'w') as f:
    f.write(c)
