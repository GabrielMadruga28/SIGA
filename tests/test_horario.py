"""Janela de horário permitido, incluindo a que cruza a meia-noite."""
from datetime import time

import app as siga


def usuario(inicio, fim):
    return {"hora_inicio": inicio, "hora_fim": fim}


def test_sem_horario_libera_qualquer_hora():
    assert siga.dentro_do_horario_permitido(usuario(None, None), time(3, 0))
    assert siga.dentro_do_horario_permitido(usuario("", ""), time(15, 0))


def test_janela_normal():
    u = usuario("08:00", "18:00")
    assert siga.dentro_do_horario_permitido(u, time(8, 0))
    assert siga.dentro_do_horario_permitido(u, time(12, 30))
    assert siga.dentro_do_horario_permitido(u, time(18, 0))
    assert not siga.dentro_do_horario_permitido(u, time(7, 59))
    assert not siga.dentro_do_horario_permitido(u, time(18, 1))


def test_janela_que_cruza_a_meia_noite():
    u = usuario("22:00", "06:00")
    assert siga.dentro_do_horario_permitido(u, time(22, 0))
    assert siga.dentro_do_horario_permitido(u, time(23, 59))
    assert siga.dentro_do_horario_permitido(u, time(0, 0))
    assert siga.dentro_do_horario_permitido(u, time(5, 59))
    assert siga.dentro_do_horario_permitido(u, time(6, 0))
    assert not siga.dentro_do_horario_permitido(u, time(6, 1))
    assert not siga.dentro_do_horario_permitido(u, time(12, 0))
    assert not siga.dentro_do_horario_permitido(u, time(21, 59))


def test_horario_invalido_e_ignorado():
    assert siga.dentro_do_horario_permitido(usuario("abc", "18:00"), time(3, 0))
