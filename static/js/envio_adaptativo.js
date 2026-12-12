/*
 * Laço de envio adaptativo dos quadros da câmera (SIGA).
 *
 * Em vez de mandar um quadro a cada X segundos fixos, manda o próximo
 * assim que o servidor responde ao anterior, respeitando um intervalo
 * mínimo. Nunca existe mais de um envio em andamento: se a rede ou o
 * servidor ficarem lentos, o ritmo cai sozinho em vez de acumular
 * requisições. Depois de uma falha, espera cada vez mais (até 5 s).
 *
 * Funciona no navegador (window.SIGA.criarLacoDeEnvio) e no Node, para
 * os testes automáticos (tests/js/test_envio_adaptativo.js).
 */
(function (raiz) {
  'use strict';

  var ESPERA_MAXIMA_FALHA_MS = 5000;

  function criarLacoDeEnvio(opcoes) {
    var capturar = opcoes.capturar;            // () => Promise<dados | null>
    var enviar = opcoes.enviar;                // (dados, info) => Promise<resposta>
    var intervaloMinimoMs = opcoes.intervaloMinimoMs || 400;
    var deveEnviar = opcoes.deveEnviar || function () { return true; };
    var aoResultado = opcoes.aoResultado || function () {};
    var aoErro = opcoes.aoErro || function () {};
    var agora = opcoes.agora || function () { return Date.now(); };
    var esperar = opcoes.esperar || function (ms) {
      return new Promise(function (ok) { setTimeout(ok, ms); });
    };

    var ativo = false;
    var rodando = false;
    var emAndamento = 0;
    var maximoSimultaneo = 0;
    var falhasSeguidas = 0;
    var ultimaIdaVoltaMs = null;
    var envios = 0;

    async function rodar() {
      rodando = true;
      while (ativo) {
        var inicio = agora();
        var espera = intervaloMinimoMs;
        if (deveEnviar()) {
          try {
            var dados = await capturar();
            if (dados) {
              emAndamento += 1;
              maximoSimultaneo = Math.max(maximoSimultaneo, emAndamento);
              envios += 1;
              try {
                var resposta = await enviar(dados, { idaVoltaAnteriorMs: ultimaIdaVoltaMs });
                ultimaIdaVoltaMs = agora() - inicio;
                falhasSeguidas = 0;
                aoResultado(resposta, { idaVoltaMs: ultimaIdaVoltaMs });
              } finally {
                emAndamento -= 1;
              }
            }
          } catch (erro) {
            falhasSeguidas += 1;
            espera = Math.min(intervaloMinimoMs * Math.pow(2, falhasSeguidas), ESPERA_MAXIMA_FALHA_MS);
            aoErro(erro, { falhasSeguidas: falhasSeguidas });
          }
        }
        // o intervalo mínimo conta a partir do INÍCIO do envio: se o servidor
        // demorou mais que isso, o próximo quadro sai logo em seguida
        var falta = espera - (agora() - inicio);
        if (falta > 0) await esperar(falta);
      }
      rodando = false;
    }

    return {
      iniciar: function () {
        ativo = true;
        if (!rodando) rodar();   // chamar duas vezes não cria dois laços
      },
      parar: function () { ativo = false; },
      estatisticas: function () {
        return {
          envios: envios,
          emAndamento: emAndamento,
          maximoSimultaneo: maximoSimultaneo,
          falhasSeguidas: falhasSeguidas,
          ultimaIdaVoltaMs: ultimaIdaVoltaMs,
        };
      },
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { criarLacoDeEnvio: criarLacoDeEnvio };
  } else {
    raiz.SIGA = raiz.SIGA || {};
    raiz.SIGA.criarLacoDeEnvio = criarLacoDeEnvio;
  }
})(typeof window !== 'undefined' ? window : globalThis);
