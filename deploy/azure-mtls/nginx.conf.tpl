worker_processes 1;
pid /tmp/nginx.pid;
error_log /dev/stderr crit;

events {
    worker_connections 128;
}

http {
    access_log off;
    server_tokens off;
    client_max_body_size 16m;
    client_header_timeout 15s;
    client_body_timeout 120s;
    send_timeout 120s;
    keepalive_timeout 15s;

    client_body_temp_path /tmp/client_body;
    proxy_temp_path /tmp/proxy;
    fastcgi_temp_path /tmp/fastcgi;
    uwsgi_temp_path /tmp/uwsgi;
    scgi_temp_path /tmp/scgi;

    proxy_http_version 1.1;
    proxy_pass_request_headers off;
    proxy_set_header Host $proxy_host;
    proxy_set_header Connection "";
    proxy_set_header Authorization $http_authorization;
    proxy_set_header Content-Type $http_content_type;
    proxy_set_header Accept $http_accept;
    proxy_connect_timeout 5s;
    proxy_send_timeout 120s;
    proxy_read_timeout 120s;
    proxy_buffering off;
    proxy_request_buffering on;
    proxy_next_upstream off;
    proxy_ignore_headers X-Accel-Redirect X-Accel-Buffering;

    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_session_tickets off;

    server {
        listen 127.0.0.1:@@PORT@@ ssl default_server;
        listen @@OVERLAY@@:@@PORT@@ ssl default_server;
        ssl_reject_handshake on;
        return 404;
    }

    server {
        listen 127.0.0.1:@@PORT@@ ssl;
        listen @@OVERLAY@@:@@PORT@@ ssl;
        server_name arca-model.internal;
        ssl_certificate /certs/server.pem;
        ssl_certificate_key /certs/server.key;
        ssl_client_certificate /certs/client-ca.pem;
        ssl_verify_client on;
        ssl_verify_depth 2;

        # Exact-match request_uri checks also reject query strings and normalized path aliases.
        location = /apertus/v1/models {
            if ($request_method != GET) { return 405; }
            if ($request_uri != "/apertus/v1/models") { return 404; }
            proxy_pass http://127.0.0.1:@@APERTUS@@/v1/models;
        }

        location = /apertus/v1/chat/completions {
            if ($request_method != POST) { return 405; }
            if ($request_uri != "/apertus/v1/chat/completions") { return 404; }
            proxy_pass http://127.0.0.1:@@APERTUS@@/v1/chat/completions;
        }

        location = /oblique/v1/classify {
            if ($request_method != POST) { return 405; }
            if ($request_uri != "/oblique/v1/classify") { return 404; }
            proxy_pass http://127.0.0.1:@@OBLIQUE@@/v1/classify;
        }

        location = /oblique/v1/training/status {
            if ($request_method != GET) { return 405; }
            if ($request_uri != "/oblique/v1/training/status") { return 404; }
            proxy_pass http://127.0.0.1:@@OBLIQUE@@/v1/training/status;
        }

        location = /voice/v1/voice {
            if ($request_method != GET) { return 405; }
            if ($request_uri != "/voice/v1/voice") { return 404; }
            if ($http_upgrade !~* "^websocket$") { return 400; }
            if ($http_sec_websocket_version != "13") { return 400; }

            # Overriding proxy_set_header here replaces the inherited header list.
            proxy_set_header Host $proxy_host;
            proxy_set_header Authorization $http_authorization;
            proxy_set_header Upgrade websocket;
            proxy_set_header Connection upgrade;
            proxy_set_header Sec-WebSocket-Key $http_sec_websocket_key;
            proxy_set_header Sec-WebSocket-Version 13;
            proxy_connect_timeout 3s;
            proxy_send_timeout 30m;
            proxy_read_timeout 30m;
            proxy_pass http://127.0.0.1:@@VOICE@@/v1/voice;
        }

        location / {
            return 404;
        }
    }
}
