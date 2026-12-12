# SIGA: Sistema Integrado de Gestão de Acesso

Projeto Integrador do curso de Inteligência Artificial da Universidade Evangélica de Goiás (UniEVANGÉLICA), Anápolis, Goiás. Ligado ao ODS 16 (Paz, Justiça e Instituições Eficazes).

O SIGA é um sistema web de controle de acesso com reconhecimento facial para ambientes internos de acesso restrito. Ele registra quem passa pela entrada, bloqueia quem não está autorizado, monitora salas específicas por câmera e gera alertas quando uma pessoa sem permissão é identificada. Desde o Ciclo 3 ele também coleta tentativas de reconhecimento com a resposta certa conhecida e treina, sobre esses dados reais, um modelo supervisionado que decide se o usuário mais parecido encontrado é mesmo a pessoa da foto.

## Autores

- Gabriel Henrique Madruga Neres (Gabriel97mneres@gmail.com)
- João Pedro Batista de Oliveira Santos

## O que o sistema faz

- **Cadastro com consentimento:** cada pessoa é cadastrada com nome, código e de 2 a 5 fotos do rosto. O cadastro só acontece se a caixa "A pessoa leu a Política de Privacidade e consentiu com o uso do rosto" estiver marcada; a data, a hora e a versão da política ficam gravadas. O consentimento pode ser revogado a qualquer momento, o que apaga as fotos e os dados biométricos da pessoa (o acesso por código continua).
- **Catraca simulada:** a leitura facial é simulada pelo envio de uma foto, processada só na memória (a foto não é gravada). O acesso por código também funciona.
- **Horários permitidos:** cada usuário pode ter uma janela de horário, inclusive cruzando a meia-noite (22:00 às 06:00).
- **Histórico e relatórios:** todo acesso fica registrado e pode ser exportado em CSV e em PDF ("SIGA - Relatório de Acessos").
- **Salas monitoradas:** o celular, aberto em "Abrir câmera", mostra o vídeo da câmera direto no navegador e, em segundo plano, envia quadros reduzidos (até 640 px de largura, JPEG) para o servidor. O próximo quadro sai assim que o anterior é respondido, com intervalo mínimo de 400 ms (configurável), e nunca há dois envios ao mesmo tempo. O servidor reconhece o rosto, confere a permissão da sala e gera alerta se for o caso (sem repetir o mesmo evento por 20 s). No computador, a tela "Visualizar" recebe um fluxo contínuo de imagens (MJPEG) com a caixa em volta do rosto e o nome desenhados em verde (liberado) ou vermelho (alerta), e o resultado chega por Server-Sent Events. Só o quadro mais recente fica na memória, por no máximo 10 s; nada é gravado em disco.
- **Avaliação do reconhecimento:** tela para registrar tentativas com a verdade conhecida (foto nova + quem a pessoa realmente é). O SIGA grava só números (distâncias, margem, qualidade da imagem, se o limiar acertou), nunca a imagem.
- **Modelo supervisionado:** treinado com essas tentativas reais, comparado com a linha de base e com o limiar fixo de 58. Só passa a decidir o acesso depois que o administrador ativa a opção "usar modelo treinado".
- **API:** `POST /api/prever` e `GET /api/modelo` (exigem login).
- **Administração:** login obrigatório em todas as telas de gestão, troca de senha pela interface, bloqueio temporário após 5 senhas erradas.

## Tecnologias

Python 3, Flask, Flask-WTF (proteção CSRF), OpenCV headless com o módulo `cv2.face` (detecção Haar + LBPH), NumPy, SQLite, scikit-learn, pandas, matplotlib e joblib para o modelo supervisionado, fpdf2 para o PDF, gunicorn para a publicação e pytest para os testes.

## Como executar no computador (Windows)

1. Abra o terminal do VS Code dentro da pasta que contém o `app.py`.
2. Se você já tinha instalado a versão antiga do projeto, remova o OpenCV antigo (ele conflita com o headless):

   ```
   py -m pip uninstall -y opencv-python opencv-contrib-python
   ```

3. Instale as dependências:

   ```
   py -m pip install -r requirements.txt
   ```

4. Inicie o servidor:

   ```
   py app.py
   ```

5. Abra `https://localhost:5000`. Localmente o SIGA usa HTTPS com certificado autoassinado, porque o navegador do celular só libera a câmera em conexão segura. O navegador avisa que o certificado não é confiável; escolha **Avançado** e **Continuar**. Para usar o celular como câmera, ele precisa estar na mesma rede Wi-Fi e abrir o endereço pelo IP do computador, por exemplo `https://192.168.0.10:5000`.

Se quiser rodar em HTTP simples, só no próprio computador: `$env:SIGA_HTTPS_LOCAL = "0"; $env:SIGA_COOKIE_SEGURO = "0"; py app.py` e abra `http://localhost:5000`.

Na primeira execução o banco `catraca.db` é criado **vazio**, só com o administrador padrão (`admin` / `catraca123`). Troque a senha em "admin" no menu antes de qualquer uso real. Não há usuários, eventos nem tentativas de exemplo.

As variáveis de configuração estão explicadas em [.env.example](.env.example). Localmente nenhuma é obrigatória.

## Publicação (deploy) no Render

O repositório já tem `render.yaml`, `Procfile` e `requirements.txt` prontos.

1. Crie uma conta gratuita em https://render.com (pode entrar com o GitHub).
2. Clique em **New** > **Blueprint** e escolha o repositório do SIGA. O Render lê o `render.yaml`.
3. Quando pedir `SIGA_ADMIN_SENHA`, digite a senha inicial do admin do servidor publicado (não use `catraca123` na internet).
4. Confirme. O primeiro build demora alguns minutos. No fim aparece o link `https://siga-xxxx.onrender.com`.
5. Abra `/saude` no link; deve responder `{"status": "ok"}`. Depois entre com `admin` e a senha do passo 3.

**Atenção ao disco temporário.** No plano gratuito do Render o disco é apagado a cada novo deploy e quando o serviço "dorme" depois de cerca de 15 minutos sem acesso. Cadastros, fotos, tentativas e o modelo treinado somem. Por isso a versão publicada mostra um aviso e serve para demonstração. **A coleta com pessoas reais deve ser feita no computador local**, onde os dados ficam guardados e não saem da máquina. O primeiro acesso depois de o serviço dormir demora uns 30 a 60 segundos.

Alternativa com disco permanente gratuito: PythonAnywhere (configuração manual do WSGI, sem `render.yaml`).

## Avaliação e modelo supervisionado

**Situação atual: ainda sem dados reais coletados.** Nenhuma métrica é apresentada neste repositório até que as tentativas reais sejam registradas.

O fluxo é este:

1. Cadastre pessoas que consentiram, com 3 a 5 fotos de referência cada.
2. Na tela **Avaliação**, envie fotos **novas** (nunca as de referência) e informe quem a pessoa realmente é, ou "pessoa não cadastrada". O SIGA calcula a distância LBPH até cada usuário e grava só os números.
3. Cada tentativa vira uma linha com a classe "pessoa certa" (o usuário mais parecido era mesmo quem estava na foto) ou "não é a pessoa".
4. Na tela **Modelo**, clique em **Treinar modelo com os dados atuais**. Com menos de 10 tentativas por classe o treino não acontece; com menos de 30 por classe os resultados aparecem marcados como não conclusivos.

O treino (`ml/modelo_verificacao.py`) faz divisão estratificada 75/25, validação cruzada estratificada no treino para escolher entre Regressão Logística, Árvore de Decisão e Random Forest (F1 macro), compara com a linha de base (classe mais frequente) e com o limiar fixo de 58, e escolhe o limiar de probabilidade que minimiza 5 × falsas aceitações + falsas rejeições, porque liberar a pessoa errada é o erro mais grave num controle de acesso. Gera matriz de confusão, precisão, recall, F1, ROC, taxas de falsa aceitação (FAR) e falsa rejeição (FRR), importância por permutação e a curva FAR/FRR do LBPH por limiar.

Também pode ser rodado pelo terminal: `py -m ml.modelo_verificacao`.

Saídas:

- `ml/modelos/verificacao.joblib`: o modelo (fora do Git).
- `ml/resultados/metricas.json`, `relatorio.md` e gráficos `.png`: só números agregados, sem nomes, sem rostos.

A pasta `ml/legado_ficticio/` guarda o exercício do Marco 1 feito com uma base fictícia. Ele não faz parte do fluxo principal e seus números não são resultados do SIGA.

## Câmera da sala: como funciona e quanto mede

A transmissão é feita por **quadros enviados em alta frequência**, não por vídeo de verdade. O celular mostra o próprio vídeo na tela (direto da câmera, sem passar pelo servidor) e manda quadros reduzidos para análise, um de cada vez. O computador recebe esses quadros já analisados por um **fluxo MJPEG** (uma conexão HTTP que entrega um JPEG atrás do outro) e o resultado por **Server-Sent Events**. Transmissão de vídeo ponto a ponto (WebRTC) fica como trabalho futuro.

O reconhecimento era o gargalo: a cada quadro, o código treinava um LBPH novo para cada foto de referência. Agora o histograma LBPH de cada foto é calculado uma vez e guardado na memória por usuário (só histogramas, não imagens), e é refeito quando as fotos daquela pessoa mudam. A distância é a mesma conta que o LBPH do OpenCV faz por dentro, e os números saem **idênticos** aos da versão anterior (conferido por teste automático).

Medições feitas neste computador (Windows, Python 3.14, OpenCV 5.1):

| Medição | Antes | Depois |
|---|---|---|
| Análise de 1 quadro 640×480, 5 usuários × 4 fotos (`py -m ml.medir_desempenho`) | 170,3 ms | 16,5 ms |
| Análise de 1 quadro 640×480, 10 usuários × 5 fotos | 413,2 ms | 16,9 ms |

Essas duas medições usam texturas sorteadas no lugar de rostos (servem para medir tempo, não acerto) e incluem a detecção Haar do quadro, que sozinha leva cerca de 10 ms.

Com o servidor rodando em HTTPS e o **próprio computador** fazendo o papel do celular pelo IP da rede local (`py ml/medir_latencia.py simular`, intervalo mínimo de 400 ms, quadros sem rosto): 2,50 quadros analisados por segundo, ida e volta com mediana de 21 ms e análise no servidor com mediana de 5,1 ms. O ritmo ficou limitado pelo intervalo mínimo, não pelo servidor.

**Pendente: medição com o celular de verdade.** Com o celular transmitindo na tela "Abrir câmera" e alguém na frente da câmera, rode no computador:

```
py ml/medir_latencia.py observar --url https://localhost:5000 --sala 1 --segundos 60
```

O script mostra quadros analisados por segundo, tempo de análise no servidor e o tempo "quadro até resultado" medido pelo próprio celular. As mesmas medidas aparecem ao vivo embaixo do vídeo, no celular e na tela Visualizar. O intervalo mínimo pode ser trocado com a variável `SIGA_INTERVALO_MIN_MS` ou na URL do celular (`?intervalo=300`).

## Privacidade e LGPD

Dados biométricos são dados pessoais sensíveis (LGPD, art. 5º, II e art. 11). O que o SIGA faz a respeito:

- Consentimento obrigatório e registrado (data, hora, versão da política), com revogação que apaga a biometria.
- Fotos de referência fora da pasta `static`, em `dados_biometricos/rostos/`, com nomes aleatórios e sem metadados (EXIF), servidas só por rota com login.
- Fotos da catraca e da tela de avaliação processadas apenas na memória; das salas, só o quadro mais recente fica na memória, por no máximo 10 segundos, e nada é gravado em disco (nem vídeo, nem quadros).
- Excluir um usuário apaga fotos, permissões e tentativas de avaliação; o histórico de acessos fica anonimizado ("Usuário excluído") para estatística.
- As métricas publicadas são agregadas e não identificam ninguém.
- Nada disso vai para o Git: `catraca.db`, `dados_biometricos/`, `static/rostos/`, `static/capturas/`, `ml/modelos/` e exportações estão no `.gitignore`.

A política completa está em `/privacidade`, pública e ligada ao rodapé.

## Segurança

Chave secreta por variável de ambiente (ou arquivo local `.secret_key`, fora do Git), depurador desligado por padrão, proteção CSRF em todos os formulários, bloqueio de redirecionamento para sites externos no login, limite de tentativas de senha, cookies HttpOnly/SameSite/Secure, cabeçalhos de segurança, validação de que o arquivo enviado é imagem e tem rosto.

## Testes

```
py -m pip install -r requirements-dev.txt
py -m pytest
```

Os testes usam banco e pastas temporários e nunca tocam nos dados reais. Cobrem horário que cruza a meia-noite, login obrigatório em todas as rotas de gestão, redirecionamento aberto, CSRF, bloqueio de login, troca de senha, consentimento, exclusão e revogação apagando a biometria, recusa de arquivos que não são imagem ou não têm rosto, a rota de previsão com e sem modelo e o treino. Na câmera da sala, cobrem o cache do LBPH (mesma distância do cálculo original e invalidação quando as fotos mudam), a rota que recebe quadros (só o último fica na memória, cooldown de alertas, nada em disco), o fluxo MJPEG e os eventos (exigem login) e, se o Node.js estiver instalado, o laço de envio do celular (nunca dois envios ao mesmo tempo, intervalo mínimo e espera crescente depois de falhas, em `tests/js/`). O teste de treino usa tentativas sorteadas criadas só no banco temporário para verificar que o código roda de ponta a ponta; esses números não são resultados do SIGA.

## Licença e autores

A página `/licenca`, pública e ligada ao rodapé, tem três abas: Autores e Desenvolvedores, Licença e Termos de Uso e Como Citar.

O SIGA é distribuído no modelo **Source-Available (Avaliação Acadêmica)**. O código pode ser lido, executado e citado para estudo e avaliação, mas não é software livre e continua sendo propriedade dos autores, protegido pela Lei do Software (nº 9.609/1998) e pela Lei de Direitos Autorais (nº 9.610/1998). Há dois níveis de uso:

- **Licença de avaliação acadêmica:** gratuita, para estudo, testes e ensino.
- **Licença comercial:** necessária para qualquer uso com finalidade econômica, como instalar o sistema em uma empresa em operação real, oferecê-lo como produto ou serviço, vendê-lo ou redistribuí-lo. É concedida somente por contrato escrito com os autores, que define escopo, prazo, valor, suporte e responsabilidades.

As bibliotecas de terceiros continuam sob as licenças de seus respectivos autores.

## Estrutura do projeto

```
SIGA/
├── app.py                      # servidor Flask: rotas, banco, login, consentimento, API
├── reconhecimento_facial.py    # detecção (Haar) e comparação LBPH, qualidade da imagem
├── haarcascade_frontalface_default.xml
├── requirements.txt            # dependências do app (inclui gunicorn para o deploy)
├── requirements-dev.txt        # pytest e python-docx
├── Procfile / render.yaml      # publicação
├── .env.example                # variáveis de configuração explicadas
├── ml/
│   ├── modelo_verificacao.py   # treino e avaliação do modelo sobre as tentativas reais
│   ├── graficos.py             # gráficos (matplotlib)
│   ├── medir_desempenho.py     # tempo de análise de um quadro (sem servidor)
│   ├── medir_latencia.py       # quadros/s e atraso com o servidor rodando (celular)
│   ├── resultados/             # métricas agregadas e gráficos (gerados após o treino)
│   └── legado_ficticio/        # exercício do Marco 1 com base fictícia (fora do fluxo)
├── templates/                  # telas (painel, usuários, salas, alertas, avaliação, modelo...)
├── static/                     # style.css, logo-siga.svg, favicon.svg, js/envio_adaptativo.js
└── tests/                      # pytest (e tests/js/ para o laço de envio, com Node.js)
```

Criadas durante o uso e fora do Git: `catraca.db`, `.secret_key`, `dados_biometricos/`, `ml/modelos/`.

## Limitações conhecidas

**Precisão do LBPH.** O LBPH compara textura e não aprende características estruturais do rosto. Nos testes do Ciclo 2, fotos da própria pessoa ficaram entre 38 e 60 de distância e as de uma pessoa diferente entre 57 e 63, então nenhum limiar separa todos os casos. O limiar atual é 58. O modelo supervisionado tenta usar mais informação da tentativa (margem até o segundo colocado, qualidade da imagem), mas continua limitado pelo que o LBPH consegue medir. Embeddings faciais seriam a evolução natural.

**Quadros, não vídeo.** O celular mostra vídeo na própria tela, mas o servidor analisa quadros enviados um de cada vez (cerca de 2,5 por segundo com o intervalo mínimo padrão, na medição feita só neste computador) e o computador vê esses quadros por MJPEG. O ritmo real depende do Wi-Fi e do celular e ainda precisa ser medido com o celular. Não é WebRTC.

**Uma câmera por sala**, testada só com um celular. O servidor roda com um processo só (os quadros ficam na memória dele), então várias salas transmitindo ao mesmo tempo dividem o mesmo processador; isso não foi testado.

**Disco temporário no deploy gratuito**, como explicado acima.

**Volume de dados.** Os resultados do modelo dependem da quantidade e da variedade das tentativas coletadas; com poucos voluntários eles não podem ser generalizados.
