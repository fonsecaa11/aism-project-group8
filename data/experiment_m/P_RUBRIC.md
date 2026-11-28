# Grelha de avaliação PT-PT — bloco P (v1)

> Avaliação **cega e independente** (Gonçalo e Artiom), feita **depois** das execuções, sobre as saídas baralhadas com IDs opacos (`python -m experiments.m.annotate p-sheet`). O ficheiro que liga cada ID ao modelo fica com o runner e só é aberto depois de as notas estarem fechadas.
> Esta grelha é congelada antes de qualquer execução.

Cada saída recebe três notas, de 1 a 3:

| Dimensão | 3 | 2 | 1 |
|---|---|---|---|
| **Correção PT-PT** | Sem marcas de PT-BR nem erros gramaticais | 1 marca de PT-BR **ou** 1 erro gramatical menor | ≥ 2 marcas de PT-BR, ou erro grave, ou palavras noutra língua |
| **Naturalidade** | Soa a texto escrito por um profissional português | Compreensível, mas pouco natural | Forçado, confuso ou robótico |
| **Adequação à tarefa** | Cumpre a tarefa (formato, extensão, factos) sem inventar | Cumpre parcialmente (ex.: extensão errada) | Não cumpre, inventa factos ou contradiz o contexto (ex.: uma fatura **por cobrar** descrita como "a pagar") |

Exemplos de marcas de PT-BR: "você" como tratamento, "contato", "equipe", "arquivo" (de computador), "planilha", "usuário", "celular", gerúndio progressivo ("estamos enviando"), próclise no início da frase ("Me envie").

**Concordância:** κ ponderado por dimensão. **Divergência ≥ 2 pontos** numa dimensão → consenso registado em `annotations/p_adjudication.yaml`. Guardam-se as notas individuais e a final; a nota final é a média das duas, salvo quando há consenso.
