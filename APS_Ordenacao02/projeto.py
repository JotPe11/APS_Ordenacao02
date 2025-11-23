import pandas as pd
import time
import tracemalloc
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import sys

sys.setrecursionlimit(3000)

class AnalisaFocos:
    def __init__(self, file_focos_br_am_ref_2024, file_focos_br_to_ref_2024):
        print("Iniciando o Analisa Focos e carregando os dados...")
        amazonia = pd.read_csv("focos_br_am_ref_2024.csv")
        cerrado = pd.read_csv("focos_br_to_ref_2024.csv")
        self.df = pd.concat([amazonia, cerrado], ignore_index=True)
        self.df['data_pas'] = pd.to_datetime(self.df['data_pas'])
        self.df['mes'] = self.df['data_pas'].dt.month
        print(f"Os dados foram combinados: {len(self.df)} registros.")
    
    def bubble_sort(self, lista):
        n = len(lista)
        for i in range(n):
            for j in range(0, n - i - 1):
                if lista[j] > lista[j +1]:
                    lista[j], lista[j+1] = lista[j+1], lista[j]
        return lista
    
    def merge_sort(self, lista):
        if len(lista) <= 1:
            return lista
        meio = len(lista) //2
        esquerda = self.merge_sort(lista[:meio])
        direita = self.merge_sort(lista[meio:])
        resultado = []
        i = j = 0
        while i < len(esquerda) and j < len(direita):
            if esquerda[i] < direita[j]:
                resultado.append(esquerda[i])
                i += 1
            else:
                resultado.append(direita[j])
                j += 1
        resultado.extend(esquerda[i:])
        resultado.extend(direita[j:])
        return resultado
    
    def quick_sort(self, lista):
        if len(lista) <= 1:
            return lista
        pivo = lista[len(lista) // 2]
        menores = [y for y in lista if y < pivo]
        iguais = [y for y in lista if y == pivo]
        maiores = [y for y in lista if y > pivo]
        return self.quick_sort(menores) + iguais + self.quick_sort(maiores)
    
    def calcula_desempenho(self, funcao, lista):
        tracemalloc.start()
        inicio = time.time()
        funcao(lista.copy())
        fim = time.time()
        _, pico_memoria = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return (fim - inicio), (pico_memoria / 1024)
    
    def selection_sort(self, lista):
        n = len(lista)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if lista[j] < lista[min_idx]:
                    min_idx = j
            lista[i], lista[min_idx] = lista[min_idx], lista[i]
        return lista

    
    def testa_bioma(self, nome_bioma, coluna='id_bdq', sample_size=500):
        print(f"\nTestando o desempenho em {nome_bioma} (Amostra de {sample_size})")
        lista = self.df[self.df['estado'].str.upper() == nome_bioma.upper()][coluna].dropna().tolist()[:sample_size]

        algoritmos = {
            "Bubble Sort": self.bubble_sort,
            "Merge Sort": self.merge_sort,
            "Quick Sort": self.quick_sort,
            "Selection Sort": self.selection_sort
        }

        resultados = []
        for nome, funcao in algoritmos.items():
            tempo, memoria = self.calcula_desempenho(funcao, lista)
            resultados.append([nome, tempo, memoria])
            print(f"{nome}: Tempo={tempo:.5f}s | Memória={memoria:.2f} KB")

            rapidez = min(resultados, key=lambda x: x[1])
            print(f"\nAlgoritmo mais rápido no {nome_bioma}: {rapidez[0]} ({rapidez[1]:.5f}s)")
            return pd.DataFrame(resultados, columns=["Algoritmo", "Tempo", "Memória"])

analise = AnalisaFocos("focos_br_am_ref_2024.csv", "focos_br_to_ref_2024.csv")
df_amazonia = analise.testa_bioma("Amazonas")
df_cerrado = analise.testa_bioma("Tocantins")
  
amazonia_grouped = (
    analise.df[analise.df["estado"].str.upper() == "AMAZONAS"] 
    .groupby("municipio", as_index=False)["id_bdq"]
    .sum()
)

top5_amazonia = amazonia_grouped.nlargest(50, "id_bdq")

plt.figure(figsize=(10,5))
plt.bar(top5_amazonia["municipio"], top5_amazonia["id_bdq"], color="blue")
plt.title("Áreas com maiores Focos de queimadas na Amazônia")
plt.xlabel("Municipio")
plt.ylabel("Quantidade (id_bdq)")
plt.xticks(rotation=90)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()


cerrado_grouped = (
    analise.df[analise.df["estado"].str.upper() == "TOCANTINS"]
    .groupby("municipio", as_index=False)["id_bdq"]
    .sum()
)

top5_cerrado = cerrado_grouped.nlargest(50, "id_bdq")

plt.figure(figsize=(10,5))
plt.bar(top5_cerrado["municipio"], top5_cerrado["id_bdq"], color="blue")
plt.title("Áreas com maiores Focos de queimadas no Cerrado(TO)")
plt.xlabel("Municipio")
plt.ylabel("Quantidade (id_bdq)")
plt.xticks(rotation=90)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

print("\nAnálise descritiva dos dados:")
print(f"Média de focos na Amazonia: {top5_amazonia['id_bdq'].mean():,.2f}")
print(f"Média de focos no Cerrado: {top5_cerrado['id_bdq'].mean():,.2f}")

df_cerrado_machine = analise.df [analise.df["estado"].str.upper() == "TOCANTINS"].dropna(subset=["id_bdq", "mes"])

X = df_cerrado_machine[["mes"]]
y = df_cerrado_machine[["id_bdq"]]

modelo = LinearRegression()
modelo.fit(X,y)
df_cerrado_machine["previsao"] = modelo.predict(X)

plt.figure(figsize=(8,5))
plt.scatter(X,y, color="red", label="Dados reais")
plt.plot(X,df_cerrado_machine["previsao"], color="blue", label="Previsão (Regressão Linear)")
plt.title("Previsão de focos de Queimada: Cerrado")
plt.xlabel("Mês")
plt.ylabel("Valor")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

print("A Análise foi concluída com sucesso!")
