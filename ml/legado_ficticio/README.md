# Legado: exemplo do Marco 1 (dados fictícios)

Esta pasta guarda apenas o exercício de modelagem feito com a base **fictícia** em Excel do Marco 1
(tabelas Pessoas, Salas, Câmeras, Eventos_Reconhecimento, Rastreamento_Corporal, Presença_Sala e Alertas).

Ela está **fora do fluxo principal do SIGA**:

- o sistema não carrega nenhum modelo daqui;
- nenhuma métrica gerada por este script é resultado do SIGA e nenhuma deve ser citada como tal;
- o modelo real do SIGA é treinado com as avaliações coletadas no próprio sistema, com pessoas
  reais que consentiram (veja `ml/modelo_verificacao.py` e a página **Modelo** do painel).

Se quiser rodar o exemplo, coloque a planilha em `dados/` (ela não vai para o Git) e execute:

```
py ml/legado_ficticio/treinar_base_marco1.py --listar
py ml/legado_ficticio/treinar_base_marco1.py
```

As saídas vão para `ml/legado_ficticio/modelos/` e `ml/legado_ficticio/resultados/`, ambas ignoradas pelo Git.
