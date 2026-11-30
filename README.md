# SoloOps

Projeto da unidade curricular **AISM — Agentes Inteligentes e Sistemas Multiagentes**.

## Grupo

- Leonardo Silva
- Artiom Gusanu
- Gonçalo Fonseca

## Vídeo e apresentação

- Vídeo: https://drive.google.com/drive/folders/1ZQsdpjdxewy_HmUmjbt3-T3zCW1c5zfJ?usp=sharing
- Apresentação da defesa: [`docs/SoloOps_Apresentacao.pdf`](docs/SoloOps_Apresentacao.pdf)

## 1. O que faz o projeto

O SoloOps é um sistema multiagente para freelancers e pequenas agências digitais. Recebe o pedido de um cliente por email, em português, e transforma-o numa proposta comercial (serviços, quantidades, preços, total, orçamento e prazo). Um segundo agente audita a proposta com regras determinísticas e um terceiro converte a proposta aprovada num plano de tarefas.

```
Commercial (proposta) → Auditor (aprovar / devolver / escalar) → Operations (plano de tarefas)
```

Um Orchestrator coordena o fluxo. Os agentes nunca falam diretamente uns com os outros: toda a comunicação usa mensagens FIPA-ACL sobre um `MessageBus`, que grava cada mensagem num registo JSONL. Se a proposta tiver erros, o Auditor devolve-a ao Commercial (no máximo 3 tentativas) e, se não ficar resolvida, escala para revisão humana.

Descrição técnica completa (arquitetura, mensagens, regras do Auditor, limitações): [`docs/SOLOOPS_SISTEMA.md`](docs/SOLOOPS_SISTEMA.md).

## 2. Instalação

### Requisitos

- **Python 3.12 ou superior** (a imagem Docker usa 3.12; testado também com 3.13).
- Não é preciso nenhuma conta, chave de API nem acesso à Internet para correr a demonstração e os testes.

### Instalar as bibliotecas

Na raiz do projeto:

```bash
python -m venv .venv
```

Ativar o ambiente virtual:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

Instalar as dependências:

```bash
pip install -r requirements.txt
```

As bibliotecas e as versões estão em [`requirements.txt`](requirements.txt): `pydantic` e `PyYAML` (sistema), `pytest` (testes) e `numpy`, `pandas`, `scikit-learn`, `scipy` e `matplotlib` (testes e código da Experiência M). A instalação demora alguns minutos.

### Dependência opcional (não é necessária para a demonstração)

[`requirements-opcional.txt`](requirements-opcional.txt) tem o `llama-cpp-python`, que só é preciso para usar o modelo de linguagem local com emails reais. Compila o `llama.cpp`, por isso precisa de um compilador C/C++ e de CMake.

### Modelo de linguagem e chaves de API

- **Demonstração e testes:** a chamada ao LLM é simulada (uma extração fixa por cenário). Não é preciso modelo, conta nem chave.
- **Modelo local (opcional):** o Commercial Agent usa o Qwen3-4B (GGUF, cerca de 2,5 GB). A versão e o SHA-256 estão em `models.lock.json`. Para o descarregar (precisa de Internet):

  ```bash
  python scripts/download_models.py --only qwen3-4b-q4km
  ```

  O ficheiro fica em `models/qwen3-4b-q4km/` (pasta ignorada pelo Git).
- **IAedu (opcional, só para a Experiência M):** é um serviço online que precisa de conta e de chave. A chave **nunca** vai para o repositório. Cria um ficheiro `.env` na raiz do projeto (já está no `.gitignore`) com:

  ```
  IAEDU_API_KEY=a_tua_chave
  IAEDU_AGENT_ID=o_id_do_agente
  IAEDU_CHANNEL_ID=o_id_do_canal
  IAEDU_BASE_URL=https://api.iaedu.pt
  ```

  O código lê estes valores das variáveis de ambiente. O `docker-compose.yml` carrega o `.env` automaticamente para o serviço `experiment-m`; fora do Docker, define as variáveis no terminal antes de correr. Se uma chave for enviada para o GitHub por engano, cancela-a de imediato e cria uma nova.

## 3. Como correr

Todos os comandos são executados na raiz do projeto, com o ambiente virtual ativo.

### Demonstração (3 cenários)

```bash
# Linux / macOS
PYTHONPATH=src:. python -m soloops.demo all
```

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src;."
python -m soloops.demo all
```

Também aceita `A`, `B` ou `C` para correr um só cenário, por exemplo `python -m soloops.demo B`. A opção `--out-dir <pasta>` muda a pasta onde o registo é gravado (por omissão, `out/demo/`).

### Testes

```bash
python -m pytest
```

### Com Docker (alternativa)

Para quem prefere um ambiente isolado e idêntico ao usado no desenvolvimento (precisa de Docker Compose v2 e de Internet no primeiro passo, que demora cerca de 15 a 20 minutos):

```bash
docker compose build m0
docker compose run --rm test python -m soloops.demo all
docker compose run --rm test
```

## 4. O que deve aparecer quando corre bem

### Demonstração

Para cada cenário, o programa mostra o `conversation_id`, todas as mensagens trocadas (performativa, tentativa, findings do Auditor), o número de tentativas e o resultado final, e o caminho do registo JSONL. No fim:

```
3/3 cenário(s) com o resultado esperado.
```

O programa termina com código 0 (código 1 se algum cenário divergir). Os três cenários são:

| Cenário | O que demonstra | Resultado final |
|---|---|---|
| A — Fluxo aprovado | Pedido → proposta de 1050 € → auditoria sem findings → plano de tarefas | `status=completed, reason=approved`, 1 tentativa |
| B — Correção automática | A 1.ª proposta esquece os "dois logótipos" → Auditor devolve (R-COM-02) → correção → aprovação | `status=completed, reason=approved`, 2 tentativas |
| C — Escalamento humano | Total de 1050 € acima do orçamento de 800 € → devolvido 2 vezes → escalado à 3.ª | `status=escalated, reason=auditor_escalate`, 3 tentativas |
| D — Prazo inventado | A extração transforma "daqui a duas semanas" em 07/12/2026 → Auditor devolve (R-COM-05) → a correção remove a data sem a substituir → escalado para revisão humana (P2) | `status=escalated, reason=auditor_escalate`, 2 tentativas |

Em cada cenário a linha `Verificação: OK (...)` confirma que o resultado é o esperado. Só a chamada ao LLM é simulada; o bus, o Orchestrator, os preços, a auditoria, a correção e o plano correm o código real.

### Testes

```
353 passed, 3 deselected
```

(cerca de 1 a 2 minutos). Os 3 testes excluídos precisam do modelo local ou de um pedido real ao IAedu e só correm se forem pedidos (`-m slow` e `-m live`).

## 5. Estrutura do repositório

```
src/soloops/               código do sistema
  core/                    contratos Pydantic, envelope FIPA-ACL, MessageBus
  agents/                  Commercial Agent e Operations Agent
  auditor/                 Auditor Agent (regras R-COM, política de decisão)
  llm/                     fornecedores de LLM (local e IAedu), prompts, registo de chamadas
  orchestrator.py          Orchestrator (coordena o fluxo e limita as tentativas)
  demo.py                  cenários de demonstração (python -m soloops.demo)
experiments/m/             código da Experiência M; o Commercial reutiliza daqui
                           o vocabulário (common.py) e o esquema de extração (schemas.py)
data/world/                servicos.csv: catálogo de serviços (preços, unidades, horas)
data/experiment_m/         casos de teste, anotações, ground truth e vocabulário de sinónimos
prompts/experiment_m/      prompts usados pelo LLM (extract_v1.txt é o do Commercial)
tests/                     testes unitários e de integração
docs/                      documentação técnica e relatórios das experiências
scripts/                   download_models.py (modelo local) e check_secrets.py (verificador de segredos)
docker/                    Dockerfile e dependências fixadas
docker-compose.yml         serviços Docker (test, experiment-m, ...)
models.lock.json           versões e SHA-256 dos modelos
pytest.ini                 configuração dos testes
requirements.txt           bibliotecas necessárias
requirements-opcional.txt  biblioteca opcional (modelo local)
```

Dados: o catálogo está em `data/world/servicos.csv` e os dados da Experiência M estão em `data/experiment_m/`. São pequenos e estão incluídos no repositório. O único ficheiro grande, o modelo Qwen3-4B, não está incluído: descarrega-se com o script indicado na secção 2.


