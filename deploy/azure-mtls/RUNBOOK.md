# Private model gateway / Pasarela privada de modelos

## English

### Prepare both ends

1. Reserve a dedicated server identity for the Brev gateway. Keep the signing keys offline. Issue a server leaf with the DNS SAN `arca-model.internal` and server-auth EKU. Issue a short-lived client-auth leaf to the Azure connector under a dedicated client CA. Give the connector the server CA, its client certificate and its key through private secret mounts. Give Brev just the server leaf/chain, its key and the public client CA. The backend and gateway retain scoped service tokens for their respective model routes.
2. Save the current private DNS records and TTLs, routing, firewall rule IDs, connector revision, client/server certificate fingerprints and expiry in the private change record. Confirm the overlay interface on Brev owns the intended bind address. On the Azure side, identify the actual private route and effective source **after** NAT, VPN, or relay translation. Correlate the selected ACA revision's test connection with the ingress flow log and the network owner's allocation. Record every verified source as an individual IPv4 `/32`. An app ingress address, a candidate public egress address or a DNS response alone does not verify the source seen by the firewall.
3. Start with ingress closed. At the boundary traversed by Azure traffic, create named allows for the approved source `/32`s, destination interface/address, TCP and gateway port; deny all other new inbound connections there. Cover the host INPUT chain for a host-network container and any public forward or security group. Preserve its other rules. Confirm the listener cannot be reached through unused public interfaces, IPv6 or a second tunnel. A container running without network capabilities cannot enforce these host rules.
4. Configure DNS and TLS separately. From the private Azure connector, the name `arca-model.internal` must resolve or route to the approved destination. Use a private split-horizon record if the connector reaches the overlay address directly. If an internal sidecar dials an approved transport IP independently, explicitly send that name as TLS SNI **and** validate the certificate chain and DNS SAN against it. Keep any internal ACA service URL as the caller's first hop. Avoid replacing the name used to verify Brev's certificate with the first hop's host, the translated source IP, or the peer IP. Scope private DNS to the intended network and save the old records before changing it.

### Brev port rule

Run the applicable command for each phase. Set placeholders to the approved values from the private change record. On a new rule, omitting `--allow` permits every source. Supply one `--allow` per approved `/32`. Capture the port ID privately and read back the effective restrictions before use.

```sh
brev ports open "$INSTANCE" "$PORT" --protocol tcp --allow "$APPROVED_EGRESS_CIDR" --json
brev ports get "$PORT_ID" --json
```

Updates replace the entire list. For a staged rotation, pass both the current CIDR and the next CIDR, adding one flag per additional approved source. After the positive canary and external denial probe, send the complete final list. The last update below illustrates a single final CIDR. Read back after each change.

```sh
brev ports update "$PORT_ID" --allow "$APPROVED_EGRESS_CIDR" --allow "$NEXT_CIDR" --json
brev ports get "$PORT_ID" --json
brev ports update "$PORT_ID" --allow "$NEXT_CIDR" --json
brev ports get "$PORT_ID" --json
```

### Launch and check

A group-writable ancestor is permitted only when its Linux primary group is named for the operator and the local account/group databases identify the operator as its sole member. Keep the state directory itself at 0700.

Run the launcher from this directory on the Brev Linux host with Python 3, Docker and OpenSSL (`openssl x509`). It checks the server leaf SAN and validity interval, file permissions and key material before changing containers. Set `$STATE` to a canonical absolute directory owned by the non-root Docker operator with mode 0700. Use immutable versioned certificate files. Keep the server key owned by this operator with mode 0400 or 0600. The container runs under the same numeric UID and GID. Keep the secret files outside the source checkout. Shell variables below hold paths and the approved bind address. The launcher mounts the individual inputs into a non-root NGINX process. Mount only the public part of the client CA.

```sh
umask 077
python3 -B gateway.py render --overlay-ip "$OVERLAY_IP" > nginx.conf
python3 -B gateway.py deploy --overlay-ip "$OVERLAY_IP" \
  --server-cert "$SERVER_CERT" --server-key "$SERVER_KEY" \
  --client-ca "$CLIENT_CA" --state-dir "$STATE"
```

**First cutover.** Before `deploy`, inspect the selected host port with `ss -lntp` and the owner with `docker ps`. The initial judging deployment used the separately managed container `arca-model-link-mtls`. This wrapper manages its own labelled containers under `arca-model-mtls`. Record the old owner's restart policy, versioned certificates and original launch procedure privately. Gate traffic and have its operator stop the old container before deploying the wrapper on that port. Keep its mounts and previous procedure available. If this first cutover fails, stop the wrapper and have the original operator restore the old service, then repeat the checks.

Leave integration traffic disabled while an allowlisted Azure canary exercises the actual connector and route. Give the canary credentials through its existing secret provider. Record status, trace ID, latency, revision and time; keep tokens and payloads out of transcripts.

| Probe | Required observation |
| --- | --- |
| Another controlled source outside the allowlist | TCP connection fails or is filtered. A TLS certificate challenge or an HTTP response means this source reached the gateway. |
| Allowed source, absent or unrelated client leaf | The call fails at mTLS; no upstream response or model execution. A wrong server name must also fail TLS verification. |
| Valid mTLS, missing or invalid bearer | An allowed model route returns 401. Unknown paths, query strings and disallowed methods return 404 or 405. |
| Azure-to-Apertus | From the Azure canary, list `GET /apertus/v1/models`, then send a harmless new prompt to `POST /apertus/v1/chat/completions`. Verify the advertised model ID and a nonempty generated answer. Exercise streaming and verify completion when the application uses it. |
| Azure-to-Oblique | Send a permitted synthetic product image as JSON `image_base64` to `POST /oblique/v1/classify`. Require a 200 result, all six valid catalogue labels, model identity and a trace ID. Check `GET /oblique/v1/training/status` against the actual trainer state. |
| Azure-to-voice, when enabled | Open an authenticated WebSocket to `/voice/v1/voice`, expect 101 and exercise one synthetic audio exchange with a bounded timeout. A successful upgrade alone establishes the handshake only. |

Enable the verified integration for user traffic after the checks pass. Deployment retains the previous release for rollback. Once the external end-to-end checks pass and the previous release is no longer needed, run `python3 -B gateway.py retire --state-dir "$STATE"` before deploying another new version. The HTTP upstream inactivity limit is 120 seconds and the voice inactivity limit is 30 minutes. Apply caller deadlines where elapsed request time matters.

### Rotate, restore and retire

- Monitor leaf and CA expiry. For planned rotation, add the next **public** trust anchor to the relevant bundle first, deploy the renewed leaf/key to the presenting side, restart that side with its new versioned mounts, then rerun the Azure and rejection tests. Remove retired issuers and credentials, roll all replicas and close old long-lived sessions. For a compromised client key, close its network access immediately, replace the issuing trust anchor if needed to exclude that still-valid leaf, and verify the former credential is rejected.
- For a source change, add only the new verified `/32`, canary from that source, cut over, and remove the old rule. Keep the integration gated if the egress IP can change without notice. Repeat the external-source denial check after the change.
- To restore the last known gateway configuration, keep integration traffic disabled and run `python3 -B gateway.py rollback --state-dir "$STATE"`. Restore its matching ACA connector revision, server trust and client identity from the private change record. Restore the previous private A record, TTL, zone link or sidecar target/SNI as applicable. Verify DNS inside the running revision after cache expiry, renew connections, then rerun the entire smoke matrix. Restore only credentials that are still trusted.
- To retire, disable the integration, revoke source allows and close active sessions, then run `python3 -B gateway.py stop --state-dir "$STATE"` to remove the managed gateway containers. Remove this deployment's private DNS records, forwarding rules, private zone links if dedicated, mounted secret references and retired certificates on both ends. Verify the old name, port and credential no longer reach the service. Remove the project-owned Brev port with `brev ports remove "$PORT_ID"`, then use `brev ports get "$PORT_ID" --json` and confirm the mapping is absent. Recheck connectivity independently. Retain the change record and purge retired private material under the operator's retention policy.

## Español

### Preparar ambos extremos

1. Reserve una identidad de servidor para la pasarela de Brev. Mantenga fuera de línea las claves de firma. Emita un certificado de servidor con SAN DNS `arca-model.internal` y uso de servidor TLS, y uno de cliente de corta duración para el conector de Azure con una CA exclusiva. Monte en Azure la CA pública del servidor y la identidad del cliente como secretos privados. Entregue a Brev la cadena del servidor, su clave y la CA pública del cliente. Cada servicio conserva su propio token.
2. Registre de forma privada los registros DNS y sus TTL, rutas, reglas existentes, revisión de ACA, huellas y caducidad de certificados. Confirme la IP de enlace en la interfaz privada de Brev. Identifique la ruta desde la revisión de ACA y el origen efectivo tras NAT, VPN o intermediario. Correlacione una conexión de prueba con el registro del cortafuegos receptor y con la asignación del operador. Registre cada origen IPv4 comprobado como `/32`. La IP de entrada de la aplicación y las posibles IP de salida requieren esta comprobación.
3. Mantenga la entrada cerrada mientras configura permisos individuales para cada `/32`, el destino, el puerto y TCP. Deniegue otras conexiones nuevas a ese puerto. Aplique las reglas de entrada al host y a los reenvíos o grupos de seguridad que atraviese el tráfico. Compruebe interfaces públicas, IPv6 y túneles alternativos. El contenedor comparte la red del host y carece de permisos para configurar su cortafuegos.
4. Si Azure llega directamente a la red privada, asocie `arca-model.internal` al destino aprobado mediante DNS privado de horizonte dividido. Si un sidecar conecta mediante una IP de transporte, configure por separado la IP y el nombre que envía como SNI. Verifique la cadena y el SAN contra `arca-model.internal`. La aplicación puede llamar primero a una URL interna de ACA. La dirección de ese primer salto y la IP de origen traducida tienen funciones distintas. Guarde la configuración DNS anterior y limite la zona a la red prevista.

### Regla de puerto en Brev

En los bloques de «Brev port rule», sustituya las variables por los valores aprobados del registro privado. Al crear el puerto TCP, omitir `--allow` permite acceso desde cualquier origen. Repita ese indicador por cada `/32` aprobado. Anote el identificador del puerto y consulte con `brev ports get "$PORT_ID" --json` las restricciones efectivas. Al actualizar, la lista enviada reemplaza la anterior completa. Durante la rotación conserve los orígenes vigentes junto con el nuevo, haga las pruebas y finalmente envíe todos los que deban permanecer. Compruebe el resultado tras cada operación.

### Desplegar y verificar

Un directorio superior con escritura para el grupo se acepta solo cuando el grupo principal de Linux lleva el nombre del operador y las bases de cuentas y grupos identifican a este operador como su único miembro. El directorio de estado conserva los permisos 0700.

Prepare Python 3, Docker y OpenSSL (`openssl x509`) en el host Linux de Brev. El lanzador comprueba el SAN, la vigencia del certificado de servidor, los permisos y el material de clave antes de cambiar los contenedores. Ejecute el bloque de órdenes de «Launch and check». Asigne a `$STATE` la ruta absoluta canónica de un directorio propiedad del operador de Docker sin privilegios, con modo 0700. Use certificados versionados. La clave del servidor debe pertenecer al operador con modo 0400 o 0600. El contenedor utiliza su UID y GID numéricos. Las variables contienen rutas de archivo y la dirección autorizada de la interfaz. Mantenga las claves fuera del repositorio y monte únicamente la parte pública de la CA del cliente.

**Primer cambio de gestor.** Antes de `deploy`, compruebe el puerto con `ss -lntp` y su propietario con `docker ps`. En la primera demostración se utilizó `arca-model-link-mtls`, administrado de forma independiente. El lanzador gestiona únicamente sus propios contenedores etiquetados bajo `arca-model-mtls`. Registre en privado la política de reinicio, los certificados versionados y la orden original de arranque. Cierre el tráfico y solicite al responsable anterior que detenga su contenedor antes de reutilizar el puerto. Conserve los montajes y el procedimiento anterior. Si falla el primer cambio, detenga el lanzador, pida al operador que restaure el servicio original y repita las pruebas.

Mantenga cerrada la integración para usuarios durante las pruebas. Desde una revisión piloto de Azure, utilice su proveedor de secretos y registre solo el estado, el identificador de traza, la revisión, la latencia y la hora.

| Prueba | Resultado exigido |
| --- | --- |
| Origen controlado ajeno a la lista | La conexión TCP falla o se filtra. Una negociación TLS o respuesta HTTP demuestra que se ha alcanzado la pasarela. |
| Origen permitido sin certificado, con certificado ajeno o con nombre de servidor erróneo | Falla la autenticación TLS y no se ejecuta el modelo. |
| mTLS válido, token ausente o incorrecto | Una ruta válida devuelve 401. Las rutas desconocidas, consultas y métodos prohibidos devuelven 404 o 405. |
| Apertus desde Azure | Consulte `GET /apertus/v1/models` y envíe una pregunta inocua a `POST /apertus/v1/chat/completions`. Compruebe la identidad del modelo, la respuesta y el fin del flujo cuando se use streaming. |
| Oblique desde Azure | Envíe una imagen sintética en `image_base64` a `POST /oblique/v1/classify`. Exija 200, seis etiquetas del vocabulario, la identidad del modelo y la traza. Contraste `GET /oblique/v1/training/status` con el estado real del entrenamiento. |
| Voz desde Azure, si está habilitada | Abra un WebSocket autenticado en `/voice/v1/voice`, compruebe el 101 y complete un intercambio de audio sintético con plazo máximo. |

Habilite el tráfico de usuarios al superar estas pruebas. El despliegue conserva la versión anterior para poder volver a ella. Cuando se superen las pruebas externas de extremo a extremo y ya no se necesite esa versión, ejecute `python3 -B gateway.py retire --state-dir "$STATE"` antes de desplegar otra versión. HTTP permite 120 segundos de inactividad y voz permite 30 minutos. Defina el plazo total en el cliente.

### Rotar, restaurar y retirar

- Supervise la caducidad de las identidades y las CA. Para renovar, añada primero la siguiente CA pública al extremo que verifica, despliegue la nueva identidad versionada en el extremo que la presenta, reinícielo y repita las pruebas. Retire la CA anterior, reinicie todas las réplicas y cierre las sesiones antiguas. Si se filtra una clave de cliente, cierre su acceso de red, sustituya el emisor si hace falta para excluir esa identidad todavía válida y demuestre que el certificado anterior falla.
- Si cambia el origen, añada el nuevo `/32` verificado, haga la prueba piloto, cambie el tráfico y retire la regla anterior. Si la IP de salida es impredecible, mantenga la integración cerrada. Vuelva a comprobar el rechazo desde un origen externo.
- Para restaurar, deshabilite la integración y ejecute `python3 -B gateway.py rollback --state-dir "$STATE"`. Restaure la revisión de ACA, la CA y la identidad correspondiente desde el registro privado. Reponga el registro A privado, TTL, enlace de zona o IP/SNI del sidecar. Compruebe la resolución dentro de la revisión cuando caduque la caché, renueve conexiones y repita todas las pruebas. Utilice credenciales que sigan siendo de confianza.
- Para retirar el servicio, deshabilite la integración, revoque las reglas y cierre las sesiones. Ejecute `python3 -B gateway.py stop --state-dir "$STATE"` para eliminar los contenedores de la pasarela gestionada. Elimine los registros DNS, reenvíos, enlaces de zona exclusivos, referencias de secretos y certificados retirados de ambos extremos. Verifique que el nombre, puerto y credenciales anteriores han dejado de dar acceso. Elimine el mapeo de Brev con `brev ports remove "$PORT_ID"` y compruebe su ausencia con `brev ports get "$PORT_ID" --json`. Vuelva a comprobar el acceso desde fuera. Conserve el registro de la operación y elimine el material privado según la política de conservación.
