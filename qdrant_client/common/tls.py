import os
import ssl
from typing import Any

import httpx2


def with_ssl_context(client_args: dict[str, Any]) -> dict[str, Any]:
    """Builds the `ssl.SSLContext` for certificates given as paths in `verify` and `cert`.

    httpx2 deprecates both forms, and rejects them together. Only paths can be sent to upload
    workers, since an `ssl.SSLContext` can't be pickled, so it's built where the REST client is.
    """
    verify, cert = client_args.get("verify", True), client_args.get("cert")
    if not isinstance(verify, str) and not cert:
        return client_args

    if isinstance(verify, str):
        is_dir = os.path.isdir(verify)
        context = ssl.create_default_context(
            cafile=None if is_dir else verify, capath=verify if is_dir else None
        )
    else:
        context = httpx2.create_ssl_context(
            verify=verify, trust_env=client_args.get("trust_env", True)
        )
    if cert:
        # a path to a file with both the certificate and the key, or (cert, key[, password])
        context.load_cert_chain(*((cert,) if isinstance(cert, str) else cert))

    client_args = {key: value for key, value in client_args.items() if key != "cert"}
    return {**client_args, "verify": context}
