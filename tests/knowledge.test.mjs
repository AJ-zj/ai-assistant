import assert from "node:assert/strict";
import test from "node:test";
import { parseAclInput, readAcl } from "../webui/static/knowledge.js";

test("stored ACLs distinguish workspace access, selected members and invalid data", () => {
  assert.deepEqual(readAcl("[]"), []);
  assert.deepEqual(readAcl('["u1","u2","u1"]'), ["u1", "u2"]);
  for (const raw of [undefined, null, "", "[", "{}", "null", '[1]', '[" "]', '["u1",null]']) {
    assert.equal(readAcl(raw), null);
  }
});

test("ACL editing accepts comma-separated and multiline IDs without duplicates", () => {
  assert.deepEqual(parseAclInput(" u1 , u2\r\nu3，u1\n"), { users: ["u1", "u2", "u3"], error: "" });
  assert.deepEqual(parseAclInput(" \n "), { users: [], error: "" });
  assert.ok(parseAclInput(" , ，\n").error);
});

test("ACL input respects the server's user count and ID length limits", () => {
  const ids = Array.from({ length: 1000 }, (_, index) => `user-${index}`).join(",");
  assert.equal(parseAclInput(ids).error, "");
  assert.ok(parseAclInput(ids + ",another").error);
  assert.equal(parseAclInput("x".repeat(128)).error, "");
  assert.ok(parseAclInput("x".repeat(129)).error);
});
