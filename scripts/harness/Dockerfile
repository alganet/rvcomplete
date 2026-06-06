# Minimal PHP image for the hardened verification harness (verify_docker.sh).
# Includes the extensions Respect/Validation@3.1 exercises at runtime
# (mbstring, intl, ctype, filter) so legitimate validators don't false-reject.
#
# Build (from project root):  docker build -t rvc-harness:php8.5 -f scripts/harness/Dockerfile .
#
# The composer-installed vendor/ tree is mounted read-only at run time
# (-v $PROJECT:/app:ro), so it is NOT copied into the image — the image is just
# a clean PHP runtime.
FROM php:8.5-cli

RUN apt-get update \
    && apt-get install -y --no-install-recommends libicu-dev libonig-dev \
    && docker-php-ext-install -j"$(nproc)" intl mbstring \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Harden default php settings for untrusted execution.
RUN { \
      echo 'memory_limit=128M'; \
      echo 'max_execution_time=5'; \
      echo 'disable_functions=exec,shell_exec,system,passthru,proc_open,popen,pcntl_exec,curl_exec,curl_multi_exec,fsockopen,pfsockopen,stream_socket_client,stream_socket_server,unlink,rmdir,rename,symlink,link,mail,putenv'; \
    } > /usr/local/etc/php/conf.d/harness-hardening.ini

WORKDIR /app
