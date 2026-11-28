# ERRATA-001 — Erro de sintaxe YAML em `intent.sealed.yaml`

| Campo | Valor |
|---|---|
| Data | 2026-11-22 (auditoria pré-execução) |
| Ficheiro afetado | `data/experiment_m/intent.sealed.yaml` |
| SHA-256 do original (inalterado) | `f68bb5d5fa2c0499d83d05852fb0c3515f90723a53a69a616cb29dd124bc5cb1` |
| Congelado em | stage `guide` (2026-11-21T21:42:22Z) e `MANIFEST.sha256` (2026-11-21T22:25:38Z) |
| Ação sobre o original | **Nenhuma.** O ficheiro é preservado integralmente; o seu hash não muda |
| Ground truth | **Não regenerado.** O erro não afeta nenhum valor do GT |
| Autor do erro | Assistente (Claude), na redação do rascunho |

## Problema
A linha 33 contém um valor YAML que começa por uma string entre aspas seguida de mais texto, o que é inválido em YAML:

```text
  M-E28: "+ IVA"; month-year deadline
```

Um parser YAML (`yaml.safe_load`) falha com `expected <block end>, but found '<scalar>'` (linha 33, coluna 17).

## Leitura correta (texto pretendido)
O propósito de desenho do caso M-E28 é:

```text
"+ IVA"; month-year deadline
```

Ou seja, testar (1) a expressão `+ IVA` junto ao orçamento e (2) um prazo expresso como mês e ano. A forma YAML válida seria:

```yaml
  M-E28: '"+ IVA"; month-year deadline'
```

Esta forma corrigida **não foi escrita no ficheiro selado**. Fica registada só nesta errata.

## Impacto
- **Execução, pontuação e análise:** nenhum. `run.py`, `score.py`, `analyze.py` e `src/soloops/llm/*` **não leem** este ficheiro. Verificado por pesquisa no código: as únicas referências estão em `freeze.py`, que o lê como **bytes** para calcular o SHA-256, e em `annotate.py`, num comentário. O ensaio completo (AT-10) corre sobre uma cópia que contém este ficheiro inválido e passa.
- **Verificação da intenção:** o ficheiro foi lido como texto, linha a linha, e o propósito de M-E28 foi interpretado como acima (`annotations/intent_check.yaml`).
- **Integridade:** inalterada; `freeze verify` continua OK.
