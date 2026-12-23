"""Mapeia a árvore do FTP do DATASUS até os arquivos do SINAN."""

from ftplib import FTP

CAMINHOS = [
    "/",
    "/dissemin",
    "/dissemin/publicos",
    "/dissemin/publicos/SINAN",
    "/dissemin/publicos/SINAN/DADOS",
    "/dissemin/publicos/SINAN/DADOS/FINAIS",
    "/dissemin/publicos/SINAN/DADOS/PRELIM",
]

ftp = FTP("ftp.datasus.gov.br", timeout=60)
ftp.login()  # anônimo
ftp.set_pasv(True)  # essencial atrás de firewall doméstico

for caminho in CAMINHOS:
    print(f"\n{'=' * 60}\n{caminho}\n{'=' * 60}")
    try:
        ftp.cwd(caminho)
        itens = sorted(ftp.nlst())
    except Exception as e:
        print(f"  ERRO: {e}")
        continue

    print(f"  {len(itens)} itens")
    if "FINAIS" in caminho or "PRELIM" in caminho:
        arquivos = [i for i in itens if i.upper().startswith("CHAG")]
        print(f"  arquivos CHAG*: {len(arquivos)}")
        for c in sorted(arquivos):
            print(f"    {c}")
    else:
        for i in itens[:30]:
            print(f"    {i}")

ftp.quit()
