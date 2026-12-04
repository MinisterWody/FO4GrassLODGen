// ESLint for the WebUI page script. From a folder with eslint, @eslint/js and globals installed:
//   npx eslint -c fo4grasslod/webui_static/eslint.config.mjs fo4grasslod/webui_static/app.js
import js from '@eslint/js';
import globals from 'globals';

export default [
  js.configs.recommended,
  {
    files: ['**/*.js'],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'script',
      globals: { ...globals.browser },
    },
    rules: {
      // Functions are called from inline onclick="" handlers in index.html.
      'no-unused-vars': ['error', { vars: 'local', args: 'none', caughtErrors: 'none' }],
    },
  },
];
