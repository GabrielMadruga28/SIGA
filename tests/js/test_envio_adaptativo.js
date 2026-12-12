// Testes do laço de envio adaptativo (static/js/envio_adaptativo.js).
// Rodar sozinho: node tests/js/test_envio_adaptativo.js
// (o pytest roda este arquivo em tests/test_ao_vivo.py, se o Node existir)
'use strict';
const assert = require('node:assert');
const path = require('node:path');
const { criarLacoDeEnvio } = require(path.join(__dirname, '..', '..', 'static', 'js', 'envio_adaptativo.js'));

const dormir = (ms) => new Promise((ok) => setTimeout(ok, ms));

function servidorFalso(demoraMs, falhar = () => false) {
  const s = { emAndamento: 0, maximo: 0, recebidos: 0, infos: [] };
  s.enviar = async (dados, info) => {
    s.emAndamento += 1;
    s.maximo = Math.max(s.maximo, s.emAndamento);
    s.infos.push(info);
    try {
      await dormir(typeof demoraMs === 'function' ? demoraMs() : demoraMs);
      if (falhar()) throw new Error('falha simulada');
      s.recebidos += 1;
      return { status: 'ok' };
    } finally {
      s.emAndamento -= 1;
    }
  };
  return s;
}

async function rodarPor(ms, opcoes) {
  const laco = criarLacoDeEnvio(opcoes);
  laco.iniciar();
  laco.iniciar();               // chamar duas vezes não pode criar dois laços
  await dormir(ms);
  laco.parar();
  await dormir(400);            // deixa o último envio terminar
  return laco;
}

const testes = {
  async 'servidor lento: nunca mais de um envio ao mesmo tempo e o ritmo cai sozinho'() {
    const s = servidorFalso(() => 80 + Math.random() * 80);   // 80 a 160 ms
    await rodarPor(1200, { capturar: async () => 'quadro', enviar: s.enviar, intervaloMinimoMs: 20 });
    assert.strictEqual(s.maximo, 1);
    assert.ok(s.recebidos <= 1200 / 80 + 1, `enviou ${s.recebidos}, mais do que o servidor aguenta`);
    assert.ok(s.recebidos >= 2, `enviou só ${s.recebidos}`);   // folga para máquina ocupada
  },

  async 'servidor rápido: respeita o intervalo mínimo'() {
    const s = servidorFalso(1);
    await rodarPor(1000, { capturar: async () => 'quadro', enviar: s.enviar, intervaloMinimoMs: 100 });
    assert.strictEqual(s.maximo, 1);
    assert.ok(s.recebidos <= 11, `enviou ${s.recebidos} em 1 s com intervalo mínimo de 100 ms`);
    assert.ok(s.recebidos >= 3, `enviou só ${s.recebidos}`);   // folga para máquina ocupada
  },

  async 'falhas seguidas: espera cada vez mais em vez de insistir'() {
    const s = servidorFalso(1, () => true);
    const erros = [];
    const laco = await rodarPor(1000, {
      capturar: async () => 'quadro', enviar: s.enviar, intervaloMinimoMs: 50,
      aoErro: (e, info) => erros.push(info.falhasSeguidas),
    });
    // 100 + 200 + 400 ms de espera: no máximo 4 tentativas em 1 s (sem espera seriam ~20)
    assert.ok(s.infos.length <= 4, `tentou ${s.infos.length} vezes`);
    assert.deepStrictEqual(erros, erros.map((_, i) => i + 1));
    assert.ok(laco.estatisticas().falhasSeguidas >= 3);
  },

  async 'manda a ida e volta do quadro anterior no próximo envio'() {
    const s = servidorFalso(30);
    await rodarPor(300, { capturar: async () => 'quadro', enviar: s.enviar, intervaloMinimoMs: 10 });
    assert.strictEqual(s.infos[0].idaVoltaAnteriorMs, null);
    assert.ok(s.infos[1].idaVoltaAnteriorMs >= 25);
  },

  async 'aba escondida ou câmera sem imagem: não envia'() {
    const s = servidorFalso(1);
    await rodarPor(300, { capturar: async () => 'quadro', enviar: s.enviar, intervaloMinimoMs: 20, deveEnviar: () => false });
    await rodarPor(300, { capturar: async () => null, enviar: s.enviar, intervaloMinimoMs: 20 });
    assert.strictEqual(s.infos.length, 0);
  },
};

(async () => {
  let falhas = 0;
  for (const [nome, teste] of Object.entries(testes)) {
    try {
      await teste();
      console.log('ok   ', nome);
    } catch (erro) {
      falhas += 1;
      console.log('FALHA', nome, '\n     ', erro.message);
    }
  }
  process.exit(falhas ? 1 : 0);
})();
