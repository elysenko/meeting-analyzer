import { staysOut } from './stays-out.mjs';

export const contract = {
  name: 'member-two-stays-out',
  role: 'member-two',
  start: '/',
  ends: [{ kind: 'apiResult' }],
  description: 'Member two signs in, opens a meeting of their own, and is refused the meeting of member one.',
};

staysOut(contract.name, 'Two');
