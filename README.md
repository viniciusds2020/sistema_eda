<div align="center">

# SmartEDA

### Statistical data profiling, drift monitoring and AI-assisted insights

Biblioteca Python para analisar a qualidade dos dados, detectar mudanças entre amostras e decidir o que investigar antes de treinar ou monitorar um modelo.

[![Quality checks](https://github.com/viniciusds2020/sistema_eda/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/viniciusds2020/sistema_eda/actions/workflows/quality.yml)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.6.0-2563EB)](#)
[![pandas](https://img.shields.io/badge/pandas-supported-150458?logo=pandas)](https://pandas.pydata.org/)
[![Polars](https://img.shields.io/badge/Polars-supported-CD792C?logo=polars)](https://pola.rs/)
[![DuckDB](https://img.shields.io/badge/DuckDB-supported-FFF000?logo=duckdb&logoColor=111)](https://duckdb.org/)
[![License](https://img.shields.io/badge/license-MIT-16A34A)](#licença)

</div>

## Visão geral

1. **Diagnostique** dados tabulares, séries temporais e mudanças entre uma referência e outra amostra.
2. **Priorize** investigações com uma métrica, uma limitação e uma próxima verificação. Por exemplo, distinguir drift observado de um sinal medido em poucas linhas.
3. **Compare** estratégias de imputação, começando por uma referência simples e adicionando um modelo candidato quando houver dados para testá-lo. O SmartEDA não treina nem aplica essas estratégias.
4. **Compartilhe** a análise em HTML ou Markdown. O Insight Agent funciona localmente por padrão; o Groq é opcional.

[Início rápido](#início-rápido) · [Imputação](#comparar-estratégias-para-dados-ausentes) · [Insight Agent](#smarteda-insight-agent) · [Avaliação sem rede](#avaliação-reproduzível)

## Capacidades

| Pilar | Recursos |
|---|---|
| Profiling | estatísticas descritivas, tipos inferidos, missing, duplicadas, outliers e associações |
| Qualidade | constantes, possíveis IDs e alertas heurísticos de leakage |
| Associação | Pearson, Cramér's V, Eta-squared, ANOVA e rankings supervisionados |
| Drift | PSI, Jensen–Shannon, missing drift, categorias inéditas e mudança de schema |
| Inferência | KS, qui-quadrado, Benjamini–Hochberg FDR e Bonferroni |
| Target | drift por classe ou faixa, desbalanceamento e associação da ausência com o target |
| Pré-processamento | diagnóstico de ausências, estratégias candidatas de imputação, scaling e encoding |
| Séries temporais | frequência, gaps, tendência, autocorrelação, sazonalidade, ADF e target shift |
| Escala | pandas, Polars DataFrame/LazyFrame e DuckDB Relation |
| Investigação | plano priorizado de ações, respostas com evidências e abstenção quando faltam dados |
| Entrega | resultados Python, Markdown e HTML interativo |

## Arquitetura

```mermaid
flowchart TD
    A["pandas, Polars ou DuckDB"] --> B["SmartEDA"]
    B --> C["Profiling e qualidade"]
    B --> D["Drift e testes"]
    B --> E["Pré-processamento e séries temporais"]
    C --> F["Resultados estruturados"]
    D --> F
    E --> F
    F --> G["Relatório HTML"]
    F --> H["Insight Agent: evidência e escopo"]
    F --> I["Plano local: investigação e imputação"]
```

Polars LazyFrame e DuckDB Relation selecionam as linhas antes da conversão para pandas. A análise estatística ainda roda em pandas; a seleção aleatória pode ler toda a fonte.

## Instalação

Clone o projeto:

```bash
git clone https://github.com/viniciusds2020/sistema_eda.git
cd sistema_eda
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Para instalar também Polars, DuckDB e o diagnóstico ADF, use `python -m pip install -e ".[all]"` no lugar da última linha. O modo local não precisa de chave.

### Extras disponíveis

| Extra | Finalidade |
|---|---|
| `polars` | Polars DataFrame e LazyFrame |
| `duckdb` | DuckDB Relation |
| `timeseries` | teste ADF com statsmodels |
| `all` | todos os conectores e diagnóstico temporal completo |
| `dev` | pytest, cobertura e Ruff |

## Início rápido

Este exemplo cria dados sintéticos, mede ausências e drift, e gera um relatório sem usar rede ou credenciais.

```python
import numpy as np
import pandas as pd

from smarteda import Config, SmartEDA

i = np.arange(120)
referencia = pd.DataFrame({
    "renda": 1000.0 + 25 * i,
    "idade": 22 + i % 35,
})
referencia.loc[referencia.index[::7], "renda"] = np.nan
comparacao = referencia.assign(renda=referencia["renda"] + 1500)

eda = SmartEDA(referencia, dataset_name="Dados sintéticos", config=Config(include_plots=False))
eda.analyze()
eda.profile_train_test(comparacao)

print(eda.ask('Como imputar a coluna "renda"?'))
print(eda.explain('Qual o PSI da coluna "renda"?')["evidence"])
for acao in eda.action_plan()["actions"]:
    print(acao["priority"], acao["title"])

eda.generate_html_report("reports/eda.html", enable_agent=True)
```

O relatório usa regras locais por padrão. `include_plots=False` neste exemplo desativa os gráficos estáticos do relatório Markdown; o HTML gera suas próprias visualizações.

### Demo HTML sem credenciais

Com o pacote instalado:

```bash
python examples/demo_html.py --output reports/smarteda-demo.html
```

Abra o HTML gerado no navegador. A demo usa dados sintéticos, compara duas
distribuições e gera recomendações com regras locais, sem chamar um LLM.
Alertas de possíveis IDs não excluem colunas numéricas do perfil exploratório.

## Workflow de monitoramento

```python
train_test = eda.profile_train_test(test_df)

statistical_tests = eda.run_distribution_tests(
    test_df,
    correction="fdr_bh",
    alpha=0.05,
)

conditioned = eda.profile_target_conditioned(
    test_df,
    target_bins=5,
    min_samples=100,
)

history = eda.monitor_windows(
    {
        "2026-01": janeiro_df,
        "2026-02": fevereiro_df,
        "2026-03": marco_df,
    }
)

eda.generate_html_report("reports/monitoring.html")
```

### Testes e métricas

| Tipo de variável | Comparação | Tamanho de efeito ou indicador |
|---|---|---|
| Numérica | KS de duas amostras | estatística KS e PSI |
| Categórica | qui-quadrado de homogeneidade | Cramér's V e Jensen–Shannon |
| Missingness × target categórico | qui-quadrado | p-valor ajustado por FDR |
| Missingness × target contínuo | Mann–Whitney | p-valor ajustado por FDR |

Se a referência numérica for constante, `constant_change_rate` mede a fração
de valores finitos da comparação que difere desse valor, em vez de devolver
PSI zero. Com dados sem valores finitos ou sem faixas suficientes, o score fica
indisponível (`not_comparable`), não “drift baixo”.

O drift condicionado separa targets discretos por classe e targets contínuos por quantis calculados na referência. Isso ajuda a localizar mudanças concentradas em segmentos de risco, valor ou comportamento.

## Diagnóstico de pré-processamento

```python
preprocessing = results["preprocessing_diagnostics"]

preprocessing["missing_data"]
preprocessing["outliers"]
preprocessing["normality_tests"]
preprocessing["target_actions"]
preprocessing["prioritized_actions"]
```

O diagnóstico inclui:

- taxa de ausência e estratégia sugerida por tipo e distribuição;
- associação da ausência com o target;
- correção Benjamini–Hochberg para os testes de missingness;
- outliers por IQR e percentual afetado;
- Shapiro–Wilk com amostragem limitada;
- sugestões de `StandardScaler`, `RobustScaler`, `log1p` e Yeo–Johnson;
- recomendações para targets desbalanceados;
- ações priorizadas acompanhadas da evidência utilizada.

Imputadores, encoders, scalers e resampling devem ser ajustados dentro de cada fold de treino. As recomendações não alteram o DataFrame original.

### Comparar estratégias para dados ausentes

```python
plano = eda.missingness_plan(min_observed=50)
for coluna in plano["columns"]:
    print(coluna["column"], coluna["missing_rate"], coluna["candidates"])

print(eda.ask('Como imputar a coluna "renda"?'))
```

O retorno fica em `eda.results["missingness_plan"]`. Consulte `columns` para
ver contagens e candidatos por coluna, `supervised_alternatives` para modelos
finais que aceitam `NaN` e `validation` para o protocolo de comparação.

O plano sugere uma referência simples (mediana para números, categoria de
ausência para categorias) e, quando observações e preditores dão suporte,
um regressor ou classificador para prever a coluna faltante. O alvo e
identificadores reconhecidos não entram como preditores. Colunas sem valores
utilizáveis e alvos sem rótulo vão para revisão, não para imputação automática.
Se a ausência estiver associada ao alvo, vale testar um indicador de ausência,
desde que esteja disponível no momento da previsão.

Com `time_column` datetime e uma janela contígua, também dá para avaliar um
preenchimento limitado com observações anteriores, por entidade. Uma amostra
aleatória truncada não serve para avaliar esse preenchimento. Compare os candidatos com os
mesmos folds, sem ajustar no conjunto de validação. Mascarar valores observados
permite medir MAE ou macro-F1, mas não revela o erro nos ausentes reais.
Quando houver rótulos suficientes, compare também a métrica da tarefa, incluindo
um modelo final que aceite NaN nas entradas numéricas. O plano
não treina modelos nem altera o DataFrame.

## Séries temporais

Quando uma coluna temporal é identificada, o SmartEDA gera:

```python
temporal = results["time_series_diagnostics"]

temporal["time_axes"]
temporal["signals"]
temporal["target_temporal_analysis"]
temporal["prioritized_actions"]
```

O diagnóstico cobre:

- frequência inferida, regularidade e intervalo mediano;
- timestamps inválidos, ausentes e duplicados;
- gaps e necessidade de reindexação;
- tendência monotônica por Spearman;
- autocorrelação de primeira ordem e autocorrelação sazonal;
- mudança padronizada entre períodos;
- teste ADF opcional para estacionariedade;
- mudança temporal do target em classificação e regressão.

As ações recomendam rolling-origin ou `TimeSeriesSplit`, criação de lags com deslocamento, rolling features sem informação futura e ajuste do pré-processamento por janela de treino.

```bash
pip install -e ".[timeseries]"
```

Sem esse extra, os demais diagnósticos temporais continuam disponíveis e o ADF é marcado como indisponível.

## SmartEDA Insight Agent

O agente interpreta os resultados agregados do SmartEDA. Ele não recebe linhas do dataset.

### Modo determinístico e local

```python
insights = eda.generate_insights(provider="rules")
answer = eda.ask("Quais ações você recomenda?")

eda.generate_html_report(
    "reports/eda_with_insights.html",
    enable_agent=True,
)
```

### Perguntas com evidência rastreável

O modo local direciona perguntas sobre drift, valores ausentes, imputação,
alertas de vazamento e diagnóstico temporal às métricas correspondentes. Ele não tenta
responder sobre causas ou previsões que a análise não mediu.

```python
eda.profile_train_test(test_df)
print(eda.ask("Qual o drift de `valor_pedido`?"))
resposta = eda.explain("Qual coluna tem mais dados ausentes?")
print(resposta["status"], resposta["evidence"])
```

`explain()` não usa rede nem chave. Retorna `topic`, `status`, `answer` e
`evidence`. Cada evidência aponta para a seção de `eda.results` usada no
cálculo, além da métrica e do valor observado. Use crases ou aspas duplas para
pedir uma coluna específica. Uma comparação indisponível é marcada como
`insufficient_evidence`, não como “sem mudança”. O modo Groq segue opcional;
as hipóteses e recomendações continuam sendo sugestões, não conclusões validadas.

### Plano de investigação e escopo da evidência

O plano local não usa um modelo para escolher prioridade. Cada ação lista
o que investigar, as métricas que justificam a prioridade, limitações e a
próxima verificação. O plano não executa tratamentos nem confirma causas.

```python
eda.profile_train_test(test_df)
plano = eda.action_plan(limit=3, min_rows=30)
for item in plano["actions"]:
    print(item["priority"], item["title"])
    print(item["evidence"], item["limitation"], item["next_verification"])
```

Execute também `profile_target_conditioned()` para investigar segmentos do
alvo e `monitor_windows()` para comparar janelas nomeadas. Uma indicação
forte com amostra pequena vira uma ação de coleta ou validação, não um alerta
alto. `min_rows=30` é uma triagem, não um cálculo de poder estatístico.

Para consultas específicas, informe a coluna e, se aplicável, a janela
que já foi analisada:

```python
eda.monitor_windows({"outubro": outubro_df, "novembro": novembro_df})
pergunta = 'Qual o PSI da coluna "renda" na janela "outubro"?'
print(eda.explain(pergunta))
```

No modo Groq, o catálogo é filtrado pelo tema ou pela métrica, pela coluna e
pela janela pedida. A referência precisa pertencer a esse catálogo específico;
uma métrica de outra janela não é substituta. Se não houver evidência compatível,
o agente se abstém em vez de consultar o provedor com dados de outro escopo.

### Avaliação reproduzível

```bash
python -m examples.evaluate_insights
```

A avaliação compara o caminho local com uma resposta **simulada** do Groq
em seis casos sintéticos: drift real, amostra pequena, mudança apenas em
segmentos, coluna errada, comparação ausente e janela específica. Ela testa
seleção, citações e abstenção; não mede a qualidade de um LLM real nem usa rede.
Os mesmos casos fazem parte do pytest.

### Groq com modelo Llama configurável

```bash
export GROQ_API_KEY="sua-chave"
```

```python
insights = eda.generate_insights(
    provider="groq",
    model="llama-3.3-70b-versatile",
)

answer = eda.ask(
    "Quais variáveis representam maior risco para o modelo?",
    provider="groq",
)

eda.generate_html_report(
    "reports/eda_with_insights.html",
    enable_agent=True,
    agent_provider="groq",
)
```

O modo Groq usa um *system prompt* para separar achados, hipóteses e
recomendações. O modelo recebe um catálogo limitado de métricas agregadas e só
pode selecionar IDs desse catálogo. O Python monta os achados com os valores
originais e seus caminhos em `eda.results` (por exemplo, `/overview/n_rows`).
Se o modelo citar um ID inexistente ou devolver um formato inválido, o agente
rejeita a resposta. Um ID válido comprova que a estatística existe, não que a
hipótese sugerida pelo modelo esteja correta ou seja causal.

### Privacidade e economia de tokens

Antes da chamada externa, o SmartEDA seleciona métricas numéricas de campos
permitidos, limita a quantidade de evidências e envia JSON compacto, sem linhas
do dataset. A pergunta, o nome do dataset e rótulos de colunas podem ser
enviados ao provedor. Não inclua informações sensíveis nesses textos; use
`provider="rules"` quando não puder enviar dados agregados para fora.
A chave fica no ambiente Python e não é gravada no relatório.

A resposta gerada pode ser incorporada ao HTML, mas a credencial nunca é gravada no relatório.

## Escala e materialização

```python
from smarteda import Config, SmartEDA

eda = SmartEDA(
    polars_lazyframe,
    config=Config(sample_size=200_000),
)
```

| Fonte | Estratégia padrão com limite |
|---|---|
| pandas | amostra aleatória sem reposição |
| Polars DataFrame | `sample()` antes da conversão |
| Polars LazyFrame | seleção pela posição de linha com hash e seed, antes de `collect()` |
| DuckDB Relation | amostragem por reservatório com seed, antes de `.df()` |

`Config(sample_size=..., sample_strategy="random", random_state=42)` evita usar
apenas as primeiras linhas de uma tabela ordenada. Para um recorte intencional,
use `sample_strategy="head"` sobre uma fonte já ordenada. Sem `sample_size`, a
entrada inteira vai para pandas. Reprodutibilidade exige a mesma ordem de
entrada e o mesmo backend; não espere as mesmas linhas entre motores. Uma
amostra aleatória também pode perder segmentos raros.

O limite controla as linhas que chegam ao pandas, não a leitura ou a memória
total do motor de origem. Para séries temporais, passe uma janela contígua já
filtrada: quando a amostra aleatória atinge o limite, o SmartEDA não calcula
gaps, sazonalidade ou ADF sobre essa fatia.

## Resultados estruturados

As chaves são preenchidas à medida que você executa as análises correspondentes. `action_plan()` e `explain()` também devolvem resultados diretamente, sem precisar gravar um relatório.

| Chave | Conteúdo |
|---|---|
| `overview` | dimensões, missing, duplicadas e memória |
| `quality_diagnostics` | constantes, IDs e possíveis leakages |
| `numeric_stats` | estatísticas, outliers e normalidade |
| `categorical_stats` | frequências, entropia e categorias raras |
| `target_analysis` | relações e ranking supervisionado |
| `preprocessing_diagnostics` | sugestões e ações priorizadas |
| `missingness_plan` | diagnóstico por coluna, imputação simples, modelos candidatos e validação |
| `time_series_diagnostics` | estrutura temporal, sinais e target shift |
| `train_test_profile` | drift entre referência e comparação |
| `statistical_drift_tests` | testes, efeitos e p-valores corrigidos |
| `target_conditioned_drift` | drift dentro dos segmentos do target |
| `longitudinal_monitoring` | histórico por janela e variável |
| `ai_insights` | resumo e recomendações do agente |

## Relatórios

```python
eda.generate_report("reports/eda.md")

eda.generate_html_report(
    "reports/eda.html",
    enable_agent=True,
    agent_provider="rules",
)
```

O HTML é autocontido e reúne cartões de qualidade, tabelas estatísticas, gráficos Plotly, drift, pré-processamento, séries temporais e insights.

## Princípios estatísticos

- significância estatística não implica relevância prática;
- p-valores devem ser interpretados com tamanho de efeito;
- grandes amostras tornam testes mais sensíveis;
- PSI e Jensen–Shannon são indicadores operacionais, não testes causais;
- normalidade não é requisito para todos os modelos;
- outliers podem representar erro, evento raro ou sinal de negócio;
- condicionamento no target é diagnóstico e não substitui métricas do modelo;
- limites, janelas e estratégias devem ser calibrados por domínio.

## Desenvolvimento

```bash
python -m pip install -e ".[dev,all]"
python -m pytest --cov=smarteda --cov-report=term-missing
python -m examples.evaluate_insights
```

O [workflow de qualidade](.github/workflows/quality.yml) testa o pacote instalado, roda o Ruff nos arquivos listados no CI e gera o HTML em Python 3.9 e 3.11.

## Escopo e limites operacionais

- a análise roda em pandas, sem execução distribuída; o limite de amostra não limita a leitura da fonte;
- a biblioteca recomenda tratamentos, mas não modifica dados nem ajusta um pipeline; ajuste as etapas dentro dos folds de treino;
- o agente interpreta as evidências fornecidas; causalidade exige outro desenho de estudo;
- o ADF requer o extra `timeseries`;
- alertas de ID e leakage são heurísticos e exigem validação de domínio.

## Licença

Distribuído sob a licença MIT.

## Autor

Desenvolvido por [Vinicius de Sousa](https://github.com/viniciusds2020).

Se este projeto for útil, considere marcar o repositório com uma estrela.

