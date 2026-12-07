"""Faz o `requests` usar o repositório de certificados do sistema operacional.

Útil em redes corporativas com proxy TLS. Sem efeito colateral fora disso.
"""

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass
