FROM node:22-slim
RUN npm install -g pnpm@12

WORKDIR /app
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY . .
RUN pnpm build
EXPOSE 3000
CMD ["pnpm", "start"]
